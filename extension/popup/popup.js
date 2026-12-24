/**
 * AI Web — popup.js
 * Controller chính của Extension Popup
 * 
 * Kiến trúc:
 *  - ApiService     : Giao tiếp với Backend FastAPI
 *  - StateManager   : Quản lý state toàn cục
 *  - UIController   : Cập nhật DOM
 *  - DeepfakeModule : Logic hiển thị Deepfake results
 *  - PhishingModule : Logic hiển thị Phishing results
 *  - XAIModule      : Hiển thị giải thích AI
 */

// ============================================================
// CONFIG — Thay đổi API_BASE_URL khi deploy backend
// ============================================================
const CONFIG = {
  API_BASE_URL: 'http://127.0.0.1:8766',
  ENDPOINTS: {
    health: '/health',
    deepfake: '/api/v1/deepfake/analyze',
    videoDeepfake: '/api/v1/deepfake/video/analyze',
    phishing: '/api/v1/phishing/analyze',
    fusion: '/api/v1/fusion/analyze',
  },
  RISK_THRESHOLD: 70,
};

// ============================================================
// STATE
// ============================================================
const State = {
  currentUrl: '',
  currentTitle: '',
  scanMode: 'full',
  isScanning: false,
  mediaItems: [],
  currentTabId: null,
  mediaMode: 'image',
  mediaFilter: '',
  selectedImages: new Set(),
  imageRegions: new Map(),
  selectedVideo: null,
  mediaResults: new Map(),
  mediaAbortController: null,
  mediaSessionId: null,
  mediaActiveId: null,
  mediaProgress: '',
  mediaNotice: '',
  mediaStageDetail: '',
  mediaQueueIds: [],
  mediaStatuses: new Map(),
  mediaStartedAt: 0,
  mediaSegment: null,
  deepfakeDetailTab: 'scanner',
  scannerTabMode: false,
  scannerTabId: null,
  mediaTimer: null,
  mainScanAbortController: null,
  mainScanCancelled: false,
  results: null,
  settings: {
    apiEndpoint: CONFIG.API_BASE_URL,
    enableDeepfake: true,
    enablePhishing: true,
    autoScan: false,
    showXai: true,
    riskThreshold: CONFIG.RISK_THRESHOLD,
    deepfakeDetector: 'dfds_efficientnet_b2',
  },
};

if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((message, sender) => {
    if (message?.action !== 'mediaItemsChanged' || sender.tab?.id !== State.currentTabId || !Array.isArray(message.media)) return;
    State.mediaItems = message.media;
    const liveIds = new Set(message.media.map(item => item.id));
    State.selectedImages = new Set([...State.selectedImages].filter(id => liveIds.has(id)));
    State.imageRegions = new Map([...State.imageRegions].filter(([id]) => liveIds.has(id)));
    if (State.selectedVideo && !liveIds.has(State.selectedVideo)) State.selectedVideo = null;
    const scanner = document.getElementById('deepfakeDetailContent');
    if (scanner?.querySelector('.scanner-panel')) renderMediaScanner();
  });
}

const YuNetClientFilter = {
  sessionPromise: null,
  initializationMs: null,
  threshold: 0.60,
  async session() {
    if (!globalThis.ort) throw new Error('ONNX Runtime Web chưa được tải.');
    if (!this.sessionPromise) {
      ort.env.wasm.wasmPaths = chrome.runtime.getURL('vendor/ort/');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const started = performance.now();
      this.sessionPromise = ort.InferenceSession.create(
        chrome.runtime.getURL('vendor/face_detection_yunet_2026may.onnx'),
        { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
      ).then(session => {
        this.initializationMs = performance.now() - started;
        return session;
      }).catch(error => {
        this.sessionPromise = null;
        throw error;
      });
    }
    return this.sessionPromise;
  },
  async hasFace(imageData) {
    const session = await this.session();
    const started = performance.now();
    const srcWidth = imageData.width, srcHeight = imageData.height;
    const scale = Math.min(1, 320 / Math.max(srcWidth, srcHeight));
    const width = Math.max(32, Math.ceil(srcWidth * scale / 32) * 32);
    const height = Math.max(32, Math.ceil(srcHeight * scale / 32) * 32);
    const input = new Float32Array(3 * width * height);
    const rgba = imageData.data;
    for (let y = 0; y < height; y++) {
      const sourceY = Math.min(srcHeight - 1, Math.floor(y / scale));
      for (let x = 0; x < width; x++) {
        const sourceX = Math.min(srcWidth - 1, Math.floor(x / scale));
        const pixel = (sourceY * srcWidth + sourceX) * 4;
        const offset = y * width + x;
        input[offset] = rgba[pixel + 2];
        input[width * height + offset] = rgba[pixel + 1];
        input[2 * width * height + offset] = rgba[pixel];
      }
    }
    const outputs = await session.run({ input: new ort.Tensor('float32', input, [1, 3, height, width]) });
    const proposals = [];
    for (const stride of [8, 16, 32]) {
      const featureWidth = width / stride;
      const cls = outputs[`cls_${stride}`].data;
      const obj = outputs[`obj_${stride}`].data;
      const boxes = outputs[`bbox_${stride}`].data;
      for (let index = 0; index < cls.length; index++) {
        const score = Math.sqrt(Math.max(0, Math.min(1, cls[index])) * Math.max(0, Math.min(1, obj[index])));
        if (score < this.threshold) continue;
        const row = Math.floor(index / featureWidth), col = index % featureWidth;
        const centerX = (col + boxes[index * 4]) * stride;
        const centerY = (row + boxes[index * 4 + 1]) * stride;
        const boxWidth = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 2]))) * stride;
        const boxHeight = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 3]))) * stride;
        proposals.push({
          x: (centerX - boxWidth / 2) / scale,
          y: (centerY - boxHeight / 2) / scale,
          w: boxWidth / scale,
          h: boxHeight / scale,
          score,
        });
      }
    }
    proposals.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const candidate of proposals.slice(0, 5000)) {
      const overlaps = kept.some(other => {
        const left = Math.max(candidate.x, other.x), top = Math.max(candidate.y, other.y);
        const right = Math.min(candidate.x + candidate.w, other.x + other.w);
        const bottom = Math.min(candidate.y + candidate.h, other.y + other.h);
        const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
        const union = candidate.w * candidate.h + other.w * other.h - intersection;
        return union > 0 && intersection / union > 0.30;
      });
      if (!overlaps) kept.push(candidate);
      if (kept.length >= 50) break;
    }
    return { found: kept.length > 0, elapsedMs: performance.now() - started, faceCount: kept.length };
  },
};

function buildSafePagePayload(pageUrl, domFeatures = {}, htmlSnapshot = '') {
  const parsed = new URL(pageUrl);
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname) {
    throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
  }
  const original = String(pageUrl || '');
  const path = parsed.pathname || '/';
  const queryParameterCount = parsed.search ? parsed.search.slice(1).split('&').filter(Boolean).length : 0;
  const metrics = {
    url_length: Math.min(4096, original.length),
    path_length: Math.min(4096, path.length),
    path_depth: Math.min(128, path.split('/').filter(Boolean).length),
    query_parameter_count: Math.min(256, queryParameterCount),
    special_character_count: Math.min(4096, [...original].filter(ch => !/[\p{L}\p{N}./:?&=#%-]/u.test(ch)).length),
  };
  const modelUrl = new URL(parsed.href);
  modelUrl.username = '';
  modelUrl.password = '';
  modelUrl.hash = '';
  for (const key of [...modelUrl.searchParams.keys()]) {
    if (/(token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)/i.test(key)) {
      modelUrl.searchParams.set(key, '[redacted]');
    }
  }
  parsed.username = '';
  parsed.password = '';
  parsed.pathname = '/';
  parsed.search = '';
  parsed.hash = '';
  const safeDom = { ...(domFeatures || {}), page_url_metrics: metrics };
  delete safeDom.page_text;
  return {
    url: parsed.origin + '/', model_url: modelUrl.href, dom: safeDom,
    html_snapshot: String(htmlSnapshot || '').slice(0, 1_000_000)
  };
}

function confirmRemotePageSubmission(includeMedia = false) {
  let endpoint;
  try { endpoint = new URL(State.settings.apiEndpoint); }
  catch { throw new Error('API Endpoint không hợp lệ.'); }
  const localHosts = new Set(['localhost', '127.0.0.1', '[::1]']);
  if (localHosts.has(endpoint.hostname)) return true;
  const mediaNotice = includeMedia ? ' và media bạn đã chọn' : '';
  return window.confirm(`Tiện ích sẽ gửi địa chỉ trang đã rút gọn, nội dung văn bản trang${mediaNotice} tới máy chủ phân tích từ xa (không gửi cookie hay thông tin bạn nhập vào biểu mẫu). Bạn có đồng ý tiếp tục?`);
}

function confirmRemoteMediaSubmission(mediaType) {
  let endpoint;
  try { endpoint = new URL(State.settings.apiEndpoint); }
  catch { throw new Error('Địa chỉ máy chủ phân tích không hợp lệ.'); }
  if (['localhost', '127.0.0.1', '[::1]'].includes(endpoint.hostname)) return true;
  return window.confirm(`Tiện ích sẽ gửi ${mediaType} bạn đã chọn cùng tên miền trang tới máy chủ phân tích từ xa (không gửi cookie hay thông tin bạn nhập vào biểu mẫu). Bạn có đồng ý tiếp tục?`);
}

function redactPhishingResultForStorage(result) {
  if (!result || typeof result !== 'object') return result;
  const copy = JSON.parse(JSON.stringify(result));
  if (copy.content_analysis) delete copy.content_analysis.title;
  return copy;
}

// ============================================================
// API SERVICE — Swap ra model thật ở đây
// ============================================================
function buildApiHeaders(baseUrl, headers = {}) {
  const result = { ...headers };
  try {
    const host = new URL(baseUrl).hostname.toLowerCase();
    if (host.endsWith('.ngrok-free.dev') || host.endsWith('.ngrok.app') || host.endsWith('.ngrok.io')) {
      result['ngrok-skip-browser-warning'] = 'true';
    }
  } catch { /* Invalid API URLs are reported by the connection check. */ }
  return result;
}

const ApiService = {
  async checkHealth(baseUrl) {
    const res = await fetch(`${baseUrl}${CONFIG.ENDPOINTS.health}`, {
      headers: buildApiHeaders(baseUrl),
      signal: AbortSignal.timeout(12000),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  },

  /**
   * Phân tích Deepfake
   * @param {string} pageUrl - URL của trang
   * @param {Array}  mediaItems - [{src, type}] danh sách hình ảnh/video
   * @returns {DeepfakeResult}
   */
  async startMediaSession(mode, signal) {
    const res = await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session`, {
      method: 'POST',
      headers: buildApiHeaders(State.settings.apiEndpoint, { 'Content-Type': 'application/json' }),
      body: JSON.stringify({ mode }),
      signal: combineRequestTimeout(signal, 180000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body.session_id;
  },

  async finishMediaSession(sessionId) {
    if (!sessionId) return;
    try {
      await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        headers: buildApiHeaders(State.settings.apiEndpoint),
        signal: AbortSignal.timeout(3000),
      });
    } catch { /* Session expires server-side if the connection was lost. */ }
  },

  async analyzeDeepfake(pageUrl, mediaItems, signal, sessionId) {
    const safePage = buildSafePagePayload(pageUrl);
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.deepfake}`, {
      method: 'POST',
      headers: buildApiHeaders(State.settings.apiEndpoint, { 'Content-Type': 'application/json', 'X-Scan-Session-ID': sessionId }),
      body: JSON.stringify({
        url: safePage.url, media: mediaItems,
        detector_model: State.settings.deepfakeDetector || undefined,
      }),
      signal: combineRequestTimeout(signal, 180000),
    });
    const payload = await res.json();
    if (!res.ok) {
      const error = new Error(payload.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return payload;
  },

  async analyzeVideo(pageUrl, payload, signal) {
    const safePage = buildSafePagePayload(pageUrl);
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.videoDeepfake}`, {
      method: 'POST',
      headers: buildApiHeaders(State.settings.apiEndpoint, { 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        url: safePage.url, detector_model: State.settings.deepfakeDetector || undefined, ...payload,
      }),
      signal: combineRequestTimeout(signal, 180000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  /**
   * Phân tích Phishing/Scam
   * @param {string} pageUrl - URL đầy đủ
   * @param {string} pageContent - Nội dung text của trang (từ content script)
   * @param {object} domFeatures - Đặc trưng DOM (forms, links, etc.)
   * @returns {PhishingResult}
   */
  async analyzePhishing(pageUrl, pageContent, domFeatures, htmlSnapshot = '') {
    const safePage = buildSafePagePayload(pageUrl, domFeatures, htmlSnapshot);
    if (!confirmRemotePageSubmission()) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');

    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`, {
      method: 'POST',
      headers: buildApiHeaders(State.settings.apiEndpoint, { 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        url: safePage.url, model_url: safePage.model_url,
        content: pageContent, html_snapshot: safePage.html_snapshot, dom: safePage.dom
      }),
      signal: AbortSignal.timeout(120000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  async analyzeFusion(pageUrl, mediaItems, pageData) {
    const safePage = buildSafePagePayload(pageUrl, pageData.dom || {}, pageData.html_snapshot || '');
    if (!confirmRemotePageSubmission(true)) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`, {
      method: 'POST',
      headers: buildApiHeaders(State.settings.apiEndpoint, { 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        url: safePage.url, model_url: safePage.model_url, media: mediaItems,
        detector_model: State.settings.deepfakeDetector || undefined,
        content: pageData.content || '', html_snapshot: safePage.html_snapshot, dom: safePage.dom
      }),
      signal: AbortSignal.timeout(120000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },
};

function combineRequestTimeout(signal, timeoutMs = 65000) {
  const timeout = AbortSignal.timeout(timeoutMs);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function isRetryableScanError(error) {
  if (!error || error.name === 'AbortError') return false;
  return error.name === 'TimeoutError' || error instanceof TypeError ||
    error.status === 408 || error.status === 429 || (error.status >= 500 && error.status <= 599);
}

// ============================================================
// RISK HELPERS
// ============================================================
function getRiskThresholds() {
  const raw = Number(State.settings.riskThreshold);
  const danger = Number.isFinite(raw) ? Math.min(90, Math.max(50, raw)) : CONFIG.RISK_THRESHOLD;
  const warning = Math.min(40, Math.max(20, danger - 20));
  return { danger, warning };
}

function isCalibratedScoreType(scoreType) {
  return ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType);
}

function getScanButtonLabel(mode) {
  return ({
    full: 'Kiểm tra trang và media',
    phishing: 'Kiểm tra trang web',
    deepfake: 'Chọn ảnh/video',
  })[mode] || 'Kiểm tra trang và media';
}

function getScoreTypeLabel(scoreType) {
  return ({
    MODEL_SCORE_UNCALIBRATED: 'Điểm mô hình tham khảo (0–100)',
    CALIBRATED_RISK_SCORE: 'Điểm rủi ro (0–100)',
    CALIBRATED_PROBABILITY: 'Xác suất nghi ngờ (0–100%)',
  })[scoreType] || '';
}

function updateRiskScoreTypeMeta(scoreType) {
  const el = document.getElementById('riskScoreTypeMeta');
  if (!el) return;
  const label = getScoreTypeLabel(scoreType);
  if (!label) {
    el.hidden = true;
    el.textContent = '';
    return;
  }
  el.textContent = label;
  el.hidden = false;
}

function updateFusionRelationMeta(policy) {
  const el = document.getElementById('fusionRelationMeta');
  if (!el) return;
  if (!policy || policy.level === 'safe' || policy.decision === 'NO_CONVERGING_EVIDENCE') {
    el.hidden = true;
    el.textContent = '';
    el.className = 'fusion-relation-pill';
    return;
  }
  const tone = ['warning', 'danger'].includes(policy.level) ? policy.level : '';
  el.className = `fusion-relation-pill ${tone}`.trim();
  el.textContent = `Ảnh & nút bấm: ${policy.badge}`;
  el.title = policy.summary || policy.badge;
  el.hidden = false;
}

function updateScoreHint(text) {
  const el = document.getElementById('scoreHint');
  if (!el) return;
  const clean = String(text || '').trim();
  el.hidden = !clean;
  el.textContent = clean;
}

function getRiskLevel(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'danger';
  if (score >= warning) return 'warning';
  return 'safe';
}

function localizeUiText(text) {
  const raw = String(text || '').trim();
  if (!raw) return '';
  const exactMap = {
    'Model explanation is unavailable because the model is not configured.': 'Chưa có giải thích vì bộ phân tích chưa sẵn sàng.',
    'Model explanation is unavailable because inference failed.': 'Không tạo được giải thích vì quá trình phân tích gặp lỗi.',
    'No completed model prediction is available for explanation.': 'Chưa có kết quả hoàn chỉnh để hiển thị giải thích.',
    'The model returned no explanation evidence.': 'Hệ thống chưa ghi nhận lý do giải thích cụ thể cho mục này.',
    'The model returned no usable evidence-backed explanations.': 'Chưa có bằng chứng giải thích rõ ràng cho kết quả này.',
    'Some adapter explanation entries were omitted because they lacked safe, usable evidence.': 'Một vài chi tiết giải thích không đủ rõ ràng đã được ẩn bớt.',
    'No configured heuristic rule matched the observed metadata.': 'Không phát hiện dấu hiệu vi phạm nào theo các quy tắc kiểm tra cơ bản.',
    'No configured rule matched the available metadata. This is not a safety verdict; continue using normal caution.': 'Không phát hiện dấu hiệu bất thường nào theo bộ quy tắc. Kết quả này chỉ mang tính tham khảo, hãy luôn cẩn trọng khi thao tác.',
    'Rule indicators are heuristic evidence, not a model prediction or probability.': 'Đây là các dấu hiệu cảnh báo theo quy tắc, mang tính tham khảo thêm.',
    'Some branch explanations are unavailable.': 'Một phần giải thích chi tiết hiện chưa khả dụng.',
    'No image was selected.': 'Không có ảnh nào trên trang để kiểm tra.',
    'This pipeline accepts image inputs only.': 'Chỉ hỗ trợ kiểm tra định dạng ảnh.',
    'No usable face was detected; this input was not classified.': 'Không phát hiện khuôn mặt rõ ràng trong ảnh này nên chưa thể kết luận.',
    'Image could not be validated or decoded.': 'Không đọc được ảnh này (có thể do định dạng không hỗ trợ hoặc trang web chặn tải).',
    'No model explanation is available for this input.': 'Chưa có giải thích cho nội dung này.',
    'No model explanation is available because the image was not decoded.': 'Không có giải thích vì chưa đọc được ảnh.',
    'Deepfake model is not configured.': 'Bộ phân tích ảnh & video chưa sẵn sàng.',
    'Deepfake inference failed.': 'Phân tích ảnh & video gặp sự cố.',
    'DINOv2 + block-DCT + Grad-CAM': 'Phân tích khuôn mặt & dấu vết chỉnh sửa',
    'DINOv2 + block-DCT': 'Phân tích khuôn mặt & dấu vết chỉnh sửa',
    'Grad-CAM trên crop khuôn mặt': 'Phân tích vùng khuôn mặt',
    'Grad-CAM đa nhánh kết hợp patch không gian DINOv2 với đặc trưng DCT-8 và DCT-16 theo đầu ra hợp nhất.': 'Bản đồ màu thể hiện các vùng ảnh góp phần vào kết quả phân tích.',
    'Grad-CAM trên feature map DCT-8 đánh dấu vùng ảnh hưởng tương đối của nhánh tần số đến đầu ra hợp nhất.': 'Đã tạo bản đồ màu hiển thị vùng ảnh được hệ thống tập trung kiểm tra (bấm vào ảnh ở trên để phóng to).',
    'Hai nhánh đã hoàn tất. Kết quả Deepfake và Phishing được giữ riêng; mức liên hệ theo đồ thị DOM nằm trong multimodal_fusion.': 'Đã kiểm tra xong cả ảnh/video và trang web. Xem chi tiết từng mục ở trên hoặc phần đối chiếu bên dưới.',
    'Một nhánh chưa có kết quả hợp lệ; hãy xem trạng thái từng nhánh trước khi diễn giải đồ thị DOM.': 'Một phần kiểm tra chưa có kết quả đầy đủ; hãy xem chi tiết từng mục ở trên.',
    'Không có media hoặc dữ liệu trang phù hợp để phân tích.': 'Không tìm thấy ảnh/video hoặc nội dung trang phù hợp để kiểm tra.',
    'Đầu ra MOCK chỉ dùng kiểm tra tích hợp, không phải kết quả phát hiện.': 'Đây là dữ liệu thử nghiệm, không phải kết quả kiểm tra thật.',
    'Có lỗi ở một hoặc nhiều nhánh; không thể đưa ra kết luận tổng hợp.': 'Quá trình phân tích gặp sự cố nên chưa thể đưa ra kết luận chung.',
    'Một hoặc nhiều model chưa được cấu hình.': 'Một phần bộ phân tích hiện chưa sẵn sàng.',
    'Heuristic-only, provisional rule score. It is not an AI model prediction, not a calibrated probability, and a low score does not establish that a site is safe.': 'Điểm đánh giá sơ bộ theo quy tắc, không phải dự đoán của mô hình AI hay xác suất; điểm thấp không đủ khẳng định trang web an toàn.',
    'URL structure needs review': 'Cấu trúc địa chỉ web cần xem xét',
    'One or more URL structure rules matched. These characteristics can also occur on legitimate sites.': 'Địa chỉ web trùng một số quy tắc cấu trúc đáng chú ý (các đặc điểm này đôi khi cũng xuất hiện trên trang hợp lệ).',
    'Check the hostname carefully and open the organization’s known official site directly.': 'Kiểm tra kỹ tên miền và ưu tiên truy cập trực tiếp trang chính thức của tổ chức.',
    'Possible brand-domain impersonation': 'Nghi vấn giả mạo tên miền thương hiệu',
    'The registrable domain is a close edit-distance match to a local brand-domain reference.': 'Tên miền chính có cấu trúc gần giống tên miền của một thương hiệu.',
    'The hostname contains a Unicode confusable or punycode form matching a referenced brand label.': 'Tên miền chứa ký tự đặc biệt (Unicode/punycode) dễ gây nhầm lẫn với thương hiệu.',
    'A referenced brand label appears in a subdomain while the registrable domain differs.': 'Tên thương hiệu xuất hiện ở tên miền phụ trong khi tên miền chính lại khác.',
    'The registrable domain contains a referenced brand label plus additional characters.': 'Tên miền chính chứa tên thương hiệu kèm các ký tự bổ sung.',
    'Navigate using the brand’s verified domain or a saved bookmark; do not enter credentials here.': 'Hãy truy cập qua tên miền chính thức hoặc dấu trang đã lưu; không nhập mật khẩu tại đây.',
    'Potentially sensitive request wording': 'Ngôn từ có dấu hiệu yêu cầu thông tin nhạy cảm',
    'Matched visible-text terms can occur in legitimate instructions; this rule only records their presence.': 'Các cụm từ này có thể xuất hiện trong hướng dẫn bình thường; quy tắc này chỉ ghi nhận sự hiện diện của chúng.',
    'Verify requests through a known official channel, especially before sharing an OTP or payment details.': 'Xác minh yêu cầu qua kênh chính thức trước khi chia sẻ mã OTP hoặc thông tin thanh toán.',
    'Credential form metadata': 'Biểu mẫu thu thập thông tin đăng nhập',
    'The browser supplied form-type and action-host metadata only; no entered values were read.': 'Trình duyệt chỉ ghi nhận loại biểu mẫu và đích gửi; không đọc bất kỳ dữ liệu nào bạn nhập.',
    'Only enter credentials on the organization’s verified domain.': 'Chỉ nhập thông tin đăng nhập trên đúng tên miền chính thức của tổ chức.',
    "Only enter credentials on the organization's verified domain.": 'Chỉ nhập thông tin đăng nhập trên đúng tên miền chính thức của tổ chức.',
    'Cross-domain meta refresh observed': 'Phát hiện thẻ tự chuyển hướng sang tên miền khác',
    'The page declared a meta-refresh destination on a different registrable domain. No redirect was followed by the backend.': 'Trang khai báo tự chuyển hướng tới một tên miền khác (hệ thống chỉ ghi nhận, không tự truy cập).',
    'Inspect the destination domain before continuing.': 'Kiểm tra kỹ tên miền đích trước khi tiếp tục.',
    'Brand mention on a different domain': 'Nhắc tới thương hiệu trên tên miền khác',
    'Visible text mentions a referenced brand while form metadata indicates a credential or data-collection form.': 'Nội dung trang nhắc đến một thương hiệu trong khi trang có biểu mẫu đăng nhập hoặc thu thập dữ liệu.',
    'Confirm the page through the brand’s official website before submitting information.': 'Xác nhận lại qua trang web chính thức của thương hiệu trước khi gửi thông tin.',
    "Confirm the page through the brand's official website before submitting information.": 'Xác nhận lại qua trang web chính thức của thương hiệu trước khi gửi thông tin.',
    'The registered domain matches a known URL-shortener reference.': 'Tên miền trùng với dịch vụ rút gọn liên kết.',
    'The submitted page uses HTTP rather than HTTPS.': 'Trang web sử dụng giao thức HTTP chưa mã hóa thay vì HTTPS.',
    'The hostname contains Unicode or punycode labels.': 'Tên miền chứa ký tự Unicode hoặc punycode.',
    'The hostname is an IP address rather than a registered domain.': 'Địa chỉ trang dùng trực tiếp số IP thay vì tên miền thông thường.',
    'The URL authority contained an @ marker or user-info field.': 'Địa chỉ URL chứa ký tự @ hoặc thông tin người dùng bất thường.',
  };
  if (exactMap[raw]) return exactMap[raw];
  const rawFeatureMap = {
    url_length: 'Độ dài địa chỉ web',
    host_length: 'Độ dài tên miền',
    path_length: 'Độ dài đường dẫn trang',
    query_length: 'Độ dài tham số trên địa chỉ',
    dots: 'Số dấu chấm trong địa chỉ',
    hyphens: 'Số dấu gạch nối trong địa chỉ',
    digit_ratio: 'Tỷ lệ chữ số trong địa chỉ',
    has_userinfo: 'Ký tự @ trong địa chỉ web',
    host_is_ip: 'Dùng địa chỉ IP thay tên miền',
    is_https: 'Kết nối bảo mật HTTPS',
    dom_nodes: 'Số lượng phần tử bố cục trên trang',
    forms: 'Số lượng biểu mẫu nhập liệu',
    inputs: 'Số lượng ô nhập dữ liệu',
    password_inputs: 'Số lượng ô nhập mật khẩu',
    iframes: 'Số lượng khung nhúng (iframe)',
    scripts: 'Số lượng mã JavaScript',
    links: 'Số lượng liên kết trên trang',
    external_link_ratio: 'Tỷ lệ liên kết sang tên miền khác',
    external_form_ratio: 'Tỷ lệ biểu mẫu gửi ra tên miền khác',
    text_length: 'Độ dài nội dung văn bản',
    has_text: 'Nội dung văn bản hiển thị',
  };
  const rawFeatureMatch = /^(?:URL|Đặc trưng|Bố cục trang web|Cấu trúc DOM|Văn bản trang|Mẫu ký tự)\s*·\s*([a-z_]+)$/i.exec(raw)
    || /^([a-z_]+)$/i.exec(raw);
  if (rawFeatureMatch && rawFeatureMap[rawFeatureMatch[1].toLowerCase()]) {
    return rawFeatureMap[rawFeatureMatch[1].toLowerCase()];
  }
  if (/^Some branch explanations are unavailable/i.test(raw)) return 'Một phần giải thích chi tiết hiện chưa khả dụng.';
  if (/^No configured rule matched/i.test(raw)) return 'Không phát hiện dấu hiệu bất thường nào theo bộ quy tắc. Kết quả này chỉ mang tính tham khảo, hãy luôn cẩn trọng khi thao tác.';
  if (/^No usable face was detected/i.test(raw)) return 'Không tìm thấy khuôn mặt rõ ràng trong ảnh để kiểm tra.';
  if (/^URL\s*·\s*/i.test(raw)) return raw.replace(/^URL\s*·\s*/i, 'Từ khóa trong địa chỉ web · ');
  if (/^Văn bản trang\s*·\s*/i.test(raw)) return raw.replace(/^Văn bản trang\s*·\s*/i, 'Từ khóa trên trang · ');
  if (/^Mẫu ký tự\s*·\s*/i.test(raw)) return raw.replace(/^Mẫu ký tự\s*·\s*/i, 'Mẫu ký tự trong địa chỉ · ');
  if (/^Cấu trúc DOM\s*·\s*/i.test(raw)) return raw.replace(/^Cấu trúc DOM\s*·\s*/i, 'Bố cục trang web · ');
  if (/^Brand reference:\s*/i.test(raw)) return raw.replace(/^Brand reference:\s*/i, 'Thương hiệu được nhắc tới: ').replace(/\.$/, '');
  if (/^Page registrable domain:\s*/i.test(raw)) return raw.replace(/^Page registrable domain:\s*/i, 'Tên miền chính của trang: ').replace(/\.$/, '');
  if (/^Reference label:\s*/i.test(raw)) return raw.replace(/^Reference label:\s*/i, 'Nhãn thương hiệu tham chiếu: ').replace(/\.$/, '');
  if (/^Match type:\s*/i.test(raw)) return raw.replace(/^Match type:\s*/i, 'Kiểu khớp: ').replace(/\.$/, '');
  if (/^Observed meta-refresh count:\s*/i.test(raw)) return raw.replace(/^Observed meta-refresh count:\s*/i, 'Số lần khai báo tự chuyển trang: ').replace(/\.$/, '');
  if (/^Destination domains:\s*/i.test(raw)) return raw.replace(/^Destination domains:\s*/i, 'Tên miền đích: ').replace(/\.$/, '');
  const keywordPrefixMap = [
    [/^Login wording:\s*/i, 'Từ khóa đăng nhập: '],
    [/^Account verification wording:\s*/i, 'Từ khóa xác minh tài khoản: '],
    [/^OTP or verification-code wording:\s*/i, 'Từ khóa mã OTP / xác thực: '],
    [/^Banking or payment wording:\s*/i, 'Từ khóa ngân hàng / thanh toán: '],
    [/^Urgency or account-threat wording:\s*/i, 'Từ khóa khẩn cấp / đe dọa: '],
    [/^Prize or reward wording:\s*/i, 'Từ khóa giải thưởng / quà tặng: '],
  ];
  for (const [re, replacement] of keywordPrefixMap) {
    if (re.test(raw)) return raw.replace(re, replacement);
  }
  const pwdSameDomainMatch = /^(\d+)\s+password form\(s\)\s+observed;\s+the form action was not shown to be cross-domain\.?/i.exec(raw);
  if (pwdSameDomainMatch) return `Phát hiện ${pwdSameDomainMatch[1]} biểu mẫu nhập mật khẩu; đích gửi chưa thấy trỏ ra tên miền ngoài.`;
  const extPwdMatch = /^(\d+)\s+password form\(s\)\s+have a cross-domain action\.?/i.exec(raw);
  if (extPwdMatch) return `Phát hiện ${extPwdMatch[1]} biểu mẫu mật khẩu gửi dữ liệu ra tên miền khác.`;
  const extSensMatch = /^(\d+)\s+form\(s\)\s+with email, telephone or payment-type fields have a cross-domain action\.?/i.exec(raw);
  if (extSensMatch) return `Phát hiện ${extSensMatch[1]} biểu mẫu email/SĐT/thanh toán gửi dữ liệu ra tên miền khác.`;
  const extFormMatch = /^(\d+)\s+form action\(s\)\s+point to a different hostname\.?/i.exec(raw);
  if (extFormMatch) return `Phát hiện ${extFormMatch[1]} biểu mẫu có đích gửi trỏ sang tên miền khác.`;
  const urlLenMatch = /^URL length is\s+(\d+)\s+characters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);
  if (urlLenMatch) return `Độ dài URL là ${urlLenMatch[1]} ký tự (vượt ngưỡng ${urlLenMatch[2]}).`;
  const hostLenMatch = /^Hostname length is\s+(\d+)\s+characters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);
  if (hostLenMatch) return `Độ dài tên miền là ${hostLenMatch[1]} ký tự (vượt ngưỡng ${hostLenMatch[2]}).`;
  const digitRatioMatch = /^Hostname digit ratio is\s+([\d.]+%)\s+\(([\d.%+]+)\s+rule threshold\)\.?/i.exec(raw);
  if (digitRatioMatch) return `Tỷ lệ chữ số trong tên miền là ${digitRatioMatch[1]} (vượt ngưỡng ${digitRatioMatch[2]}).`;
  const hyphenMatch = /^URL contains\s+(\d+)\s+hyphens\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);
  if (hyphenMatch) return `URL chứa ${hyphenMatch[1]} dấu gạch nối (vượt ngưỡng ${hyphenMatch[2]}).`;
  const specialCharMatch = /^URL contains\s+(\d+)\s+unusual characters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);
  if (specialCharMatch) return `URL chứa ${specialCharMatch[1]} ký tự đặc biệt (vượt ngưỡng ${specialCharMatch[2]}).`;
  const queryParamMatch = /^URL shape contains\s+(\d+)\s+query parameters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);
  if (queryParamMatch) return `URL chứa ${queryParamMatch[1]} tham số truy vấn (vượt ngưỡng ${queryParamMatch[2]}).`;
  const subdomainMatch = /^Hostname contains\s+(\d+)\s+subdomains\.?/i.exec(raw);
  if (subdomainMatch) return `Tên miền chứa ${subdomainMatch[1]} tên miền phụ.`;
  const logitMatch = /^Đặc trưng này đóng góp\s*([+-]?\d+(?:\.\d+)?)\s*vào logit thô/i.exec(raw);
  if (logitMatch) {
    return Number(logitMatch[1]) >= 0
      ? 'Đặc trưng này làm tăng mức độ nghi ngờ của trang web.'
      : 'Đặc trưng này giúp giảm mức độ nghi ngờ của trang web.';
  }
  const singleFaceMatch = /^Đã phát hiện và chấm điểm 1 khuôn mặt\s*\(điểm phân tích\s*([\d.]+)\/100\)\.?/i.exec(raw);
  if (singleFaceMatch) return `Đã kiểm tra 1 khuôn mặt trong ảnh (${singleFaceMatch[1]}/100).`;
  const multiFaceMatch = /^Đã chấm\s+(\d+)\s+khuôn mặt riêng;\s+khuôn mặt số\s+\d+\s+có điểm cao nhất\s*\(([\d.]+)\/100\)/i.exec(raw);
  if (multiFaceMatch) return `Ảnh có ${multiFaceMatch[1]} khuôn mặt; kết quả lấy theo khuôn mặt có mức nghi ngờ cao nhất (${multiFaceMatch[2]}/100).`;
  if (/^Điểm (?:DINOv2 )?vượt ngưỡng/i.test(raw)) return 'Hệ thống nhận thấy khuôn mặt có dấu hiệu bất thường hoặc đã qua chỉnh sửa.';
  if (/^Điểm (?:DINOv2 )?nằm dưới ngưỡng/i.test(raw)) return 'Khuôn mặt trông tự nhiên, chưa thấy dấu hiệu chỉnh sửa hay giả mạo rõ rệt.';
  return raw;
}

function getClassificationLabel(value) {
  const key = String(value || '').trim().toUpperCase();
  return ({
    DEEPFAKE: 'Nghi ngờ giả mạo',
    FAKE: 'Nghi ngờ giả mạo',
    AUTHENTIC: 'Ảnh thật / Bình thường',
    REAL: 'Ảnh thật / Bình thường',
    PHISHING: 'Nghi ngờ lừa đảo',
    LEGITIMATE: 'Bình thường',
    SUSPICIOUS: 'Cần chú ý',
    SAFE: 'An toàn',
    LOW: 'Rủi ro thấp',
    MEDIUM: 'Cần chú ý',
    HIGH: 'Rủi ro cao',
    CRITICAL: 'Rủi ro nghiêm trọng',
  })[key] || value || 'Chưa phân loại';
}

function getDeepfakeNoDataShortLabel(result) {
  const err = String(result?.error || '');
  if (/no usable face/i.test(err)) return 'Không có ảnh người';
  if (/decoded|validated/i.test(err)) return 'Không đọc được ảnh';
  if (/image inputs only/i.test(err)) return 'Không phải ảnh';
  if (/no image was selected/i.test(err)) return 'Không có ảnh';
  return 'Không có dữ liệu';
}

function getPipelineStatusLabel(status) {
  const key = String(status || '').trim().toUpperCase();
  return ({
    AVAILABLE: 'Khả dụng',
    COMPLETED: 'Đã hoàn tất', PARTIAL: 'Kết quả chưa đầy đủ', NO_DATA: 'Chưa đủ dữ liệu', MODEL_NOT_CONFIGURED: 'Bộ phân tích chưa sẵn sàng',
    MODEL_ERROR: 'Đã xảy ra lỗi khi phân tích', PROCESSING: 'Đang kiểm tra', MOCK: 'Kết quả thử nghiệm', CANCELLED: 'Đã dừng', API_UNAVAILABLE: 'Không kết nối được dịch vụ',
    UNAVAILABLE: 'Hiện chưa khả dụng', UNVALIDATED: 'Kết quả chưa được kiểm chứng', VALIDATED: 'Đã được kiểm chứng', NOT_AVAILABLE: 'Chưa có dữ liệu', UNKNOWN: 'Chưa xác định',
    COMPLETED_WITH_WARNINGS: 'Hoàn tất nhưng còn lưu ý'
  })[key] || String(status || 'Chưa rõ trạng thái');
}

function isVerificationInterstitial(title) {
  return /just a moment|attention required|checking your browser|verify you are human|security check/i.test(String(title || ''));
}

function getRiskLabel(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'Rủi ro cao';
  if (score >= warning) return 'Cần chú ý';
  return 'Rủi ro thấp';
}

function getScoreColor(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'score-danger';
  if (score >= warning) return 'score-warning';
  return 'score-safe';
}

function getBarClass(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'bar-danger';
  if (score >= warning) return 'bar-warning';
  return 'bar-safe';
}

function getXaiColor(weight, direction) {
  if (direction === 'negative') return `rgba(16,185,129,${0.3 + weight * 0.7})`;
  if (weight > 0.3) return `rgba(244,63,94,${0.3 + weight * 0.7})`;
  return `rgba(245,158,11,${0.3 + weight * 0.7})`;
}

const RELATION_GRAPH_DECISION_POLICY = {
  STRUCTURAL_CONVERGENCE: {
    level: 'warning',
    badge: 'Liên kết rủi ro',
    gaugeText: '!',
    gaugeMax: 'liên kết trang',
    ringPercent: 75,
    summary: 'Phát hiện ảnh có dấu hiệu giả mạo gắn liền với nút hoặc biểu mẫu nhạy cảm trên trang nghi ngờ lừa đảo.',
    bannerLevel: 'warning',
    shouldWarnPage: true,
  },
  REVIEW_RELATIONAL_SUPPORT: {
    level: 'warning',
    badge: 'Cần xem xét liên kết',
    gaugeText: '!',
    gaugeMax: 'liên kết trang',
    ringPercent: 55,
    summary: 'Hai nhánh cùng có tín hiệu và nút/biểu mẫu nhạy cảm xuất hiện gần ảnh, nhưng liên kết trên trang chưa đủ mạnh để kết luận.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  BRANCH_CONVERGENCE: {
    level: 'warning',
    badge: 'Hai nhánh cảnh báo',
    gaugeText: '!',
    gaugeMax: 'liên kết trang',
    ringPercent: 60,
    summary: 'Cả trang web và ảnh/video đều có tín hiệu cảnh báo, nhưng chưa thấy liên kết trực tiếp giữa ảnh và nút/biểu mẫu nhạy cảm.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  BRANCH_CONVERGENCE_NO_LINKED_ACTION: {
    level: 'warning',
    badge: 'Hai nhánh cảnh báo',
    gaugeText: '!',
    gaugeMax: 'liên kết trang',
    ringPercent: 60,
    summary: 'Cả trang web và ảnh/video đều có tín hiệu cảnh báo, nhưng chưa thấy liên kết trực tiếp giữa ảnh và nút/biểu mẫu nhạy cảm.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  SINGLE_MODALITY_SIGNAL: {
    level: 'warning',
    badge: 'Cảnh báo một nhánh',
    gaugeText: '!',
    gaugeMax: 'liên kết trang',
    ringPercent: 45,
    summary: 'Một trong hai nhánh ghi nhận tín hiệu; chưa có đủ bằng chứng để kết luận liên kết.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  NO_CONVERGING_EVIDENCE: {
    level: 'safe',
    badge: 'Chưa thấy liên kết xấu',
    gaugeText: '✓',
    gaugeMax: 'liên kết trang',
    ringPercent: 100,
    summary: 'Hai nhánh hoàn tất; chưa ghi nhận dấu hiệu liên kết rủi ro giữa ảnh và nút bấm trên trang.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
};

function getRelationGraphDecision(fusionResult = {}) {
  const decision = String(fusionResult?.multimodal_fusion?.decision || '').trim();
  if (!decision || !RELATION_GRAPH_DECISION_POLICY[decision]) return null;
  if (decision === 'NO_CONVERGING_EVIDENCE' && fusionResult?.status !== 'COMPLETED') return null;
  return { decision, ...RELATION_GRAPH_DECISION_POLICY[decision] };
}

function hasCalibratedPhishingDanger(phishingResult, threshold) {
  if (!phishingResult || phishingResult.status !== 'COMPLETED') return false;
  if (isCalibratedScoreType(phishingResult.score_type)
    && Number.isFinite(phishingResult.overall_score)
    && phishingResult.overall_score >= threshold) {
    return true;
  }
  const members = Array.isArray(phishingResult.model_predictions) ? phishingResult.model_predictions : [];
  return members.some(item => (
    item?.status === 'COMPLETED'
    && isCalibratedScoreType(item?.score_type)
    && (String(item?.classification || '').toUpperCase() === 'PHISHING'
      || (Number.isFinite(Number(item?.score)) && Number(item.score) >= threshold))
  ));
}

function selectImagesForScan(media = [], limit = MAX_SCAN_IMAGES) {
  const candidates = (media || [])
    .filter(item => item?.type === 'image' && item.src)
    .map((item, index) => {
      const w = Number(item.width) || 0;
      const h = Number(item.height) || 0;
      const area = w * h;
      const substantial = w >= 96 && h >= 96 ? 1 : 0;
      const hasContext = (item.context_source && item.context_source !== 'NONE') ? 1 : 0;
      const actionLink = item.direct_action_link ? 2 : item.same_action_container ? 1 : 0;
      const loadedScore = item.loaded !== false ? 1 : 0;
      return { item, index, substantial, actionLink, hasContext, loadedScore, area };
    });
  candidates.sort((a, b) => (
    (b.substantial - a.substantial)
    || (b.actionLink - a.actionLink)
    || (b.hasContext - a.hasContext)
    || (b.loadedScore - a.loadedScore)
    || (b.area - a.area)
    || (a.index - b.index)
  ));
  return candidates.slice(0, limit).map(({ item }) => item);
}

// ============================================================
// RING ANIMATION (SVG circle)
// ============================================================
let _ringTimeoutId = null;
let _ringIntervalId = null;
function clearRingAnimation() {
  if (_ringTimeoutId !== null) {
    clearTimeout(_ringTimeoutId);
    _ringTimeoutId = null;
  }
  if (_ringIntervalId !== null) {
    clearInterval(_ringIntervalId);
    _ringIntervalId = null;
  }
}

function animateRing(score, level) {
  clearRingAnimation();
  const ring = document.getElementById('ringFill');
  const val = document.getElementById('gaugeValue');
  const circle = document.getElementById('riskCircle');
  const total = 238.76; // 2 * π * r (r=38)

  // Gradient color per level
  const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };
  ring.setAttribute('stroke', gradMap[level] || 'url(#ringGrad)');

  const offset = total - (score / 100) * total;
  _ringTimeoutId = setTimeout(() => {
    _ringTimeoutId = null;
    ring.style.strokeDashoffset = offset;
    circle.className = `risk-score-circle ${level}`;

    let current = 0;
    const step = score / 40;
    _ringIntervalId = setInterval(() => {
      current = Math.min(current + step, score);
      val.textContent = Math.round(current);
      if (current >= score) {
        clearInterval(_ringIntervalId);
        _ringIntervalId = null;
      }
    }, 25);
  }, 80);
}

// ============================================================
// UI CONTROLLER
// ============================================================
let _toastTimer = null;
function showToast(message, tone = 'info') {
  const banner = document.getElementById('toastBanner');
  if (!banner || !message) return;
  if (_toastTimer) clearTimeout(_toastTimer);
  banner.hidden = false;
  banner.textContent = String(message);
  banner.className = `toast-banner ${tone} visible`;
  _toastTimer = setTimeout(() => {
    banner.classList.remove('visible');
    setTimeout(() => { banner.hidden = true; }, 220);
  }, 2400);
}

function updateThresholdHint(value) {
  const hint = document.getElementById('thresholdHint');
  if (!hint) return;
  const num = Number(value) || 70;
  if (num < 60) {
    hint.textContent = 'Nhạy cao · cảnh báo sớm ngay khi có dấu hiệu nghi ngờ';
  } else if (num <= 75) {
    hint.textContent = 'Cân bằng (khuyên dùng) · hài hòa giữa phát hiện và giảm báo nhầm';
  } else {
    hint.textContent = 'Nghiêm ngặt · chỉ cảnh báo khi điểm rủi ro rất cao';
  }
}

function setScanProgressVisible(visible) {
  const track = document.getElementById('scanProgressTrack');
  if (track) track.hidden = !visible;
}

function updateLastScanTime(ts = Date.now()) {
  const el = document.getElementById('lastScanTime');
  if (!el) return;
  const date = new Date(ts);
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  el.textContent = `Đã cập nhật lúc ${hh}:${mm}`;
  el.hidden = false;
}

const UI = {
  showMainView() {
    document.getElementById('mainView').style.display = 'flex';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
    const historyView = document.getElementById('historyView');
    if (historyView) historyView.style.display = 'none';
  },

  showView(viewId) {
    document.getElementById('mainView').style.display = 'none';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
    const historyView = document.getElementById('historyView');
    if (historyView) historyView.style.display = 'none';
    document.getElementById(viewId).style.display = 'flex';
  },

  setUrl(url) {
    const el = document.getElementById('currentUrl');
    try {
      const parsed = new URL(url);
      el.textContent = parsed.hostname;
      el.title = parsed.hostname;
      const https = document.getElementById('httpsLabel');
      if (https) {
        const isHttps = parsed.protocol === 'https:';
        https.textContent = isHttps ? 'HTTPS' : 'HTTP';
        https.className = `https-label ${isHttps ? 'secure' : 'insecure'}`;
        https.title = isHttps
          ? 'HTTPS chỉ thể hiện kết nối được mã hóa, không khẳng định trang web an toàn.'
          : 'Trang web dùng kết nối HTTP chưa được mã hóa.';
      }
    } catch {
      el.textContent = 'Trang này không hỗ trợ quét';
      el.title = '';
      const https = document.getElementById('httpsLabel');
      if (https) {
        https.textContent = 'N/A';
        https.className = 'https-label';
        https.title = 'Trang đặc biệt của trình duyệt hoặc nội bộ không hỗ trợ quét.';
      }
    }
  },

  setPageInfo(tab) {
    this.setUrl(tab?.url || '');
    const title = document.getElementById('siteTitle');
    if (title) {
      title.textContent = String(tab?.title || '').trim() || 'Chưa có tiêu đề trang';
      title.title = title.textContent;
      State.currentTitle = title.textContent;
    }
  },

  setAnalyzing() {
    const badge = document.getElementById('riskBadge');
    const urlDot = document.getElementById('urlStatusDot');

    badge.textContent = 'Đang kiểm tra';
    badge.title = '';
    badge.className = 'risk-badge';
    document.getElementById('gaugeValue').textContent = '--';
    const gaugeMax = document.getElementById('gaugeMax');
    if (gaugeMax) gaugeMax.textContent = '/ 100';
    document.getElementById('riskStatusDot').className = 'status-dot analyzing';
    document.getElementById('riskStatusText').textContent = 'Đang xem xét trang và nội dung…';
    document.getElementById('riskCard').className = 'risk-card';
    document.getElementById('riskCircle').className = 'risk-score-circle';
    urlDot.className = 'url-status';
    setScanProgressVisible(true);
    updateRiskScoreTypeMeta('');
    updateFusionRelationMeta(null);
    updateScoreHint('');
    const lastScanEl = document.getElementById('lastScanTime');
    if (lastScanEl) lastScanEl.hidden = true;

    clearRingAnimation();
    // Reset sub-scores
    ['deepfake', 'phishing'].forEach(branch => {
      const valEl = document.getElementById(`${branch}SubVal`);
      const barEl = document.getElementById(`${branch}SubBar`);
      const cardEl = document.getElementById(`${branch}Card`);
      if (valEl) { valEl.textContent = '--'; valEl.className = 'sub-score-val'; }
      if (barEl) { barEl.style.width = '0%'; barEl.className = 'progress-fill'; barEl.style.background = ''; }
      if (cardEl) cardEl.className = 'module-card';
    });

    // Reset ring
    const ring = document.getElementById('ringFill');
    if (ring) {
      ring.setAttribute('stroke', 'url(#ringGrad)');
      ring.style.strokeDashoffset = '238.76';
    }

    ['deepfake', 'phishing'].forEach(m => {
      document.getElementById(`${m}Status`).innerHTML = '<div class="status-dot analyzing"></div>';
      document.getElementById(`${m}Body`).innerHTML = '<div class="module-skeleton"><div class="skeleton-line"></div><div class="skeleton-line short"></div></div>';
    });

    document.getElementById('xaiPanel').style.display = 'none';
  },

  renderOverallResult(deepfakeResult = {}, phishingResult = {}, fusionResult = {}) {
    setScanProgressVisible(false);
    updateLastScanTime();
    const branchScore = result => result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const df = branchScore(deepfakeResult);
    const ph = branchScore(phishingResult);
    const combined = fusionResult.fusion_score_available === true
      && fusionResult.assessment_status === 'VALIDATED'
      && fusionResult.fusion_validation_status === 'VALIDATED'
      && fusionResult.status === 'COMPLETED'
      && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(fusionResult.score_type)
      && Number.isFinite(fusionResult.combined_score)
      ? fusionResult.combined_score : null;
    const assessmentStatus = fusionResult.assessment_status || fusionResult.status || 'MODEL_NOT_CONFIGURED';
    const statusLabel = ({
      UNVALIDATED: 'Đánh giá tổng hợp chưa được kiểm định', UNAVAILABLE: 'Đánh giá tổng hợp không khả dụng',
      VALIDATED: 'Đánh giá tổng hợp đã kiểm định', ERROR: 'Lỗi đánh giá tổng hợp',
    })[assessmentStatus] || getPipelineStatusLabel(assessmentStatus);
    const riskCard = document.getElementById('riskCard');
    const badge = document.getElementById('riskBadge');
    const dot = document.getElementById('riskStatusDot');
    const text = document.getElementById('riskStatusText');
    const gaugeMax = document.getElementById('gaugeMax') || document.querySelector('.risk-score-max');
    const circle = document.getElementById('riskCircle');
    const ring = document.getElementById('ringFill');
    const relationGraphPolicy = getRelationGraphDecision(fusionResult);
    const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };
    document.getElementById('urlStatusDot').className = 'url-status';
    const branchScores = [df, ph].filter(v => v !== null);
    const maxBranchScore = branchScores.length ? Math.max(...branchScores) : null;
    const highestBranchLevel = maxBranchScore !== null ? getRiskLevel(maxBranchScore) : null;
    const levelRank = { safe: 1, warning: 2, danger: 3 };
    const maxLevel = (a, b) => ((levelRank[a] || 0) >= (levelRank[b] || 0) ? a : b);
    const actionAdvice = (lvl, policyDecision = '') => {
      if (policyDecision === 'STRUCTURAL_CONVERGENCE') {
        return 'Cảnh báo cao: ảnh nghi giả gắn với nút/biểu mẫu quan trọng trên trang đáng ngờ. Không bấm vào hoặc nhập thông tin.';
      }
      const dfLvl = df !== null ? getRiskLevel(df) : null;
      const phLvl = ph !== null ? getRiskLevel(ph) : null;
      const dfAlert = dfLvl === 'warning' || dfLvl === 'danger';
      const phAlert = phLvl === 'warning' || phLvl === 'danger';
      if (dfAlert && phAlert) {
        return 'Cảnh báo: cả trang web và ảnh/video đều có dấu hiệu bất thường. Nên kiểm chứng qua kênh chính thức trước khi tương tác.';
      }
      if (phAlert) {
        return phLvl === 'danger'
          ? 'Cảnh giác cao với trang web: không nên nhập mật khẩu, mã OTP hay thông tin thanh toán trên trang này.'
          : 'Cẩn thận với trang web: kiểm tra kỹ tên miền trước khi đăng nhập hoặc cung cấp thông tin.';
      }
      if (dfAlert) {
        return 'Trang web chưa thấy dấu hiệu lừa đảo, nhưng có ảnh/video nghi bị chỉnh sửa. Hãy kiểm chứng nguồn gốc nội dung.';
      }
      if (lvl === 'danger') {
        return 'Cảnh báo cao: phát hiện dấu hiệu rủi ro rõ rệt. Nên dừng thao tác và kiểm chứng qua kênh chính thức.';
      }
      if (lvl === 'warning') {
        return 'Cần thận trọng: có dấu hiệu bất thường trên trang. Hãy kiểm tra kỹ trước khi thao tác.';
      }
      return 'Chưa thấy dấu hiệu rủi ro rõ rệt. Bạn vẫn nên kiểm tra đúng địa chỉ web khi đăng nhập hoặc thanh toán.';
    };

    if (combined !== null) {
      const suppliedLevel = String(fusionResult.risk_level || '').toLowerCase();
      const level = ['safe', 'warning', 'danger'].includes(suppliedLevel) ? suppliedLevel : getRiskLevel(combined);
      const riskLabel = ({ safe: 'Rủi ro thấp', low: 'Rủi ro thấp', warning: 'Cần chú ý', medium: 'Cần chú ý', danger: 'Rủi ro cao', high: 'Rủi ro cao', critical: 'Rủi ro nghiêm trọng' })[suppliedLevel]
        || fusionResult.risk_level || getRiskLabel(combined);
      riskCard.className = `risk-card ${level}`;
      badge.className = `risk-badge ${level}`;
      badge.textContent = riskLabel;
      badge.title = riskLabel;
      document.getElementById('urlStatusDot').className = `url-status ${level}`;
      dot.className = `status-dot ${level}`;
      text.textContent = actionAdvice(level);
      if (gaugeMax) gaugeMax.textContent = '/ 100';
      animateRing(combined, level);
      updateRiskScoreTypeMeta('');
      updateFusionRelationMeta(relationGraphPolicy);
      updateScoreHint('');
      if (State.currentUrl) recordScanHistory(State.currentUrl, combined, level, riskLabel);
    } else if (relationGraphPolicy || (branchScores.length > 0 && ['UNVALIDATED', 'PARTIAL', 'UNAVAILABLE', 'COMPLETED'].includes(assessmentStatus))) {
      const effectiveLevel = relationGraphPolicy
        ? (highestBranchLevel ? maxLevel(relationGraphPolicy.level, highestBranchLevel) : relationGraphPolicy.level)
        : (highestBranchLevel || 'complete');
      const effectiveBadge = effectiveLevel === 'danger'
        ? 'Rủi ro cao'
        : relationGraphPolicy
          ? (relationGraphPolicy.decision === 'STRUCTURAL_CONVERGENCE'
            ? relationGraphPolicy.badge
            : effectiveLevel === 'warning'
              ? 'Cần chú ý'
              : 'Ít dấu hiệu lạ')
          : (effectiveLevel === 'warning' ? 'Cần chú ý' : 'Ít dấu hiệu lạ');
      const gaugeSymbol = effectiveLevel === 'danger' || effectiveLevel === 'warning'
        ? '!'
        : (branchScores.length > 0 || relationGraphPolicy?.decision === 'NO_CONVERGING_EVIDENCE')
          ? '✓'
          : '--';
      const ringPercent = relationGraphPolicy
        ? (effectiveLevel === 'danger' ? Math.max(relationGraphPolicy.ringPercent, 85) : relationGraphPolicy.ringPercent)
        : (effectiveLevel === 'danger' ? 85 : effectiveLevel === 'warning' ? 55 : 100);
      riskCard.className = `risk-card ${effectiveLevel}`;
      badge.className = `risk-badge ${effectiveLevel}`;
      badge.textContent = effectiveBadge;
      badge.title = relationGraphPolicy ? `${relationGraphPolicy.summary} (${statusLabel})` : statusLabel;
      document.getElementById('urlStatusDot').className = `url-status ${effectiveLevel}`;
      dot.className = `status-dot ${effectiveLevel}`;
      text.textContent = actionAdvice(effectiveLevel, relationGraphPolicy?.decision || '');
      clearRingAnimation();
      document.getElementById('gaugeValue').textContent = gaugeSymbol;
      if (gaugeMax) gaugeMax.textContent = 'Tổng quan';
      circle.className = `risk-score-circle ${effectiveLevel} mode-fusion`;
      if (ring) {
        ring.setAttribute('stroke', gradMap[effectiveLevel] || 'url(#ringGrad)');
        ring.style.strokeDashoffset = String(238.76 * (1 - ringPercent / 100));
      }
      updateRiskScoreTypeMeta('');
      updateFusionRelationMeta(relationGraphPolicy);
      updateScoreHint('Hai nhánh được chấm điểm độc lập bên dưới.');
      if (State.currentUrl && (maxBranchScore !== null || relationGraphPolicy)) {
        recordScanHistory(State.currentUrl, maxBranchScore ?? 0, effectiveLevel, effectiveBadge);
      }
    } else {
      clearRingAnimation();
      riskCard.className = 'risk-card';
      badge.className = 'risk-badge';
      badge.textContent = statusLabel;
      badge.title = statusLabel;
      dot.className = `status-dot ${fusionResult.status === 'PROCESSING' ? 'analyzing' : 'idle'}`;
      text.textContent = localizeUiText(fusionResult.overall_assessment?.summary || fusionResult.recommendation) || (fusionResult.status === 'PROCESSING' ? 'Đang kiểm tra, vui lòng chờ một chút…' : 'Chưa đủ thông tin để đưa ra đánh giá chung.');
      document.getElementById('gaugeValue').textContent = '--';
      if (gaugeMax) gaugeMax.textContent = 'Tổng quan';
      circle.className = 'risk-score-circle mode-fusion';
      if (ring) ring.style.strokeDashoffset = '238.76';
      updateRiskScoreTypeMeta('');
      updateFusionRelationMeta(null);
      updateScoreHint('');
    }
    for (const [name, score, branchResult] of [['deepfake', df, deepfakeResult], ['phishing', ph, phishingResult]]) {
      const value = document.getElementById(`${name}SubVal`);
      const bar = document.getElementById(`${name}SubBar`);
      if (score === null) {
        const isNoFaceMedia = name === 'deepfake' && branchResult?.status === 'NO_DATA';
        value.textContent = isNoFaceMedia ? getDeepfakeNoDataShortLabel(branchResult) : getPipelineStatusLabel(branchResult?.status || 'NO_DATA');
        value.className = 'sub-score-val';
        bar.className = 'progress-fill';
        bar.style.background = '';
        bar.style.width = '0%';
      } else {
        const branchLevel = getRiskLevel(score);
        value.textContent = score.toFixed(1);
        value.className = `sub-score-val score-${branchLevel}`;
        bar.style.width = `${score}%`;
        bar.className = `progress-fill fill-${branchLevel}`;
        bar.style.background = '';
      }
    }
  },

  renderSingleBranchResult(name, result) {
    setScanProgressVisible(false);
    updateLastScanTime();
    const score = result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result?.score_type)
      && Number.isFinite(result?.overall_score) ? result.overall_score : null;
    const branchLevel = score !== null ? getRiskLevel(score) : null;
    if (score !== null && State.currentUrl) {
      recordScanHistory(State.currentUrl, score, branchLevel, `${name === 'phishing' ? 'Trang web' : 'Ảnh/video'} · ${getRiskLabel(score)}`);
    }
    const label = score === null
      ? `${getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED')}${name === 'phishing' && result?.heuristic_analysis ? ' · kiểm tra dấu hiệu cơ bản' : ''}`
      : `${name === 'phishing' ? 'Trang web' : 'Ảnh & video'} · ${getRiskLabel(score)}`;
    const cardState = branchLevel || 'idle';
    document.getElementById('riskCard').className = `risk-card ${cardState}`;
    document.getElementById('riskBadge').className = `risk-badge ${cardState}`;
    document.getElementById('riskBadge').textContent = label;
    document.getElementById('riskStatusDot').className = `status-dot ${cardState}`;
    const urlDot = document.getElementById('urlStatusDot');
    if (urlDot) urlDot.className = `url-status ${branchLevel || ''}`.trim();
    document.getElementById('riskStatusText').textContent = name === 'phishing' && isVerificationInterstitial(State.currentTitle)
      ? 'Trang hiện chỉ hiển thị bước xác minh/bảo vệ. Kết quả có thể không phản ánh trang gốc.'
      : name === 'phishing'
        ? 'Kết quả kiểm tra trang web.'
        : 'Kết quả kiểm tra ảnh và video.';
    const gaugeMax = document.getElementById('gaugeMax');
    const ring = document.getElementById('ringFill');
    const circle = document.getElementById('riskCircle');
    updateFusionRelationMeta(null);
    updateScoreHint('');
    if (score !== null) {
      if (gaugeMax) gaugeMax.textContent = '/ 100';
      animateRing(score, getRiskLevel(score));
      updateRiskScoreTypeMeta(result?.score_type);
    } else {
      updateRiskScoreTypeMeta('');
      document.getElementById('gaugeValue').textContent = '--';
      if (gaugeMax) gaugeMax.textContent = '/ 100';
      circle.className = 'risk-score-circle';
      if (ring) ring.style.strokeDashoffset = '238.76';
    }
    for (const branch of ['deepfake', 'phishing']) {
      const selected = branch === name;
      const value = document.getElementById(`${branch}SubVal`);
      const bar = document.getElementById(`${branch}SubBar`);
      value.textContent = selected && score !== null ? score.toFixed(0) : selected ? getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED') : '--';
      if (selected && score !== null) {
        const branchLevel = getRiskLevel(score);
        value.className = `sub-score-val score-${branchLevel}`;
        bar.style.width = `${score}%`;
        bar.className = `progress-fill fill-${branchLevel}`;
        bar.style.background = '';
      } else {
        value.className = 'sub-score-val';
        bar.className = 'progress-fill';
        bar.style.background = '';
        bar.style.width = '0%';
      }
    }
  },

  renderDeepfakeModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const level = score !== null ? getRiskLevel(score) : result.status === 'COMPLETED' ? 'complete' : 'idle';
    const card = document.getElementById('deepfakeCard');
    card.className = `module-card ${level}`;
    document.getElementById('deepfakeStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    const hasHeatmap = (result.items || []).flatMap(item => item.artifacts || []).some(value => typeof value === 'string' && value.startsWith('data:image/jpeg;base64,'));
    const heatmapNote = hasHeatmap ? '<div class="module-extra-note">Có vùng ảnh đáng chú ý trong chi tiết</div>' : '';
    const barClass = score !== null ? `mini-bar-fill ${getBarClass(score)}` : 'mini-bar-fill';
    const barStyle = `width:${score ?? 0}%`;
    const noDataLabel = result.status === 'NO_DATA'
      ? getDeepfakeNoDataShortLabel(result)
      : getPipelineStatusLabel(result.status || 'NO_DATA');
    const idleDetail = result.error
      ? localizeUiText(result.error)
      : (result.status === 'NO_DATA'
        ? 'Không tìm thấy ảnh phù hợp để kiểm tra.'
        : getPipelineStatusLabel(result.status || 'NO_DATA'));
    document.getElementById('deepfakeCount').textContent = score === null
      ? noDataLabel
      : `${result.media_count ?? 0} mục · ${result.flagged_count ?? 0} đáng ngờ${result.status === 'MOCK' ? ' · THỬ NGHIỆM' : ''}`;
    document.getElementById('deepfakeBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(idleDetail)}</div>`
      : `<div class="module-score-display"><span class="module-score-val score-${level}">${score.toFixed(1)}</span><span class="module-score-label">${escapeHtml(getRiskLabel(score))}</span></div><div class="mini-bar"><div class="${barClass}" style="${barStyle}"></div></div>${heatmapNote}`;
  },

  renderPhishingModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const heuristic = result.heuristic_analysis;
    const level = score !== null ? getRiskLevel(score) : result.status === 'COMPLETED' ? 'complete' : 'idle';
    const barClass = score !== null ? `mini-bar-fill ${getBarClass(score)}` : 'mini-bar-fill';
    const barStyle = `width:${score ?? 0}%`;
    document.getElementById('phishingCard').className = `module-card ${level}`;
    document.getElementById('phishingStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    document.getElementById('phishingSignals').textContent = score === null
      ? `${getPipelineStatusLabel(result.status || 'NO_DATA')}${heuristic ? ` · ${result.rule_indicators?.length || 0} dấu hiệu` : ''}`
      : `${result.signals_count ?? 0} tín hiệu${result.status === 'MOCK' ? ' · THỬ NGHIỆM' : ''}`;
    document.getElementById('phishingBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(localizeUiText(result.error) || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>${heuristic && Number.isFinite(Number(heuristic.score)) ? `<div class="module-score-display"><span class="module-score-val">${Number(heuristic.score).toFixed(0)}</span><span class="module-score-label">Kiểm tra sơ bộ · ${escapeHtml(getClassificationLabel(heuristic.risk_level || 'tạm thời'))}</span></div>` : ''}`
      : `<div class="module-score-display"><span class="module-score-val score-${level}">${score.toFixed(1)}</span><span class="module-score-label">${escapeHtml(getRiskLabel(score))}</span></div><div class="mini-bar"><div class="${barClass}" style="${barStyle}"></div></div>`;
  },

  renderXAI(deepfakeResult, phishingResult, fusionResult = {}) {
    const panel = document.getElementById('xaiPanel');
    if (!State.settings.showXai) {
      panel.style.display = 'none';
      return;
    }

    panel.style.display = 'block';
    const container = document.getElementById('xaiFactors');
    const renderHighlight = (item, fallbackTag, sourcePrefix = '', maxAbsContribution = 0) => {
      const badge = formatXaiBadge(item, fallbackTag, maxAbsContribution);
      const evidenceLines = getFriendlyXaiEvidence(item).slice(0, 1)
        .map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('');
      const prefixHtml = sourcePrefix ? `<span class="xai-source-prefix">${escapeHtml(sourcePrefix)} · </span>` : '';
      return `<div class="xai-factor"><div class="xai-factor-header"><span class="xai-factor-name">${prefixHtml}${escapeHtml(localizeUiText(item.name))}</span>${badge}</div>${evidenceLines}</div>`;
    };

    const dfItems = Array.isArray(deepfakeResult?.explanation?.items) ? deepfakeResult.explanation.items : [];
    const phModelItems = dedupeXaiItems(Array.isArray(phishingResult?.model_explanation?.items) ? phishingResult.model_explanation.items : []);
    const phRuleItems = Array.isArray(phishingResult?.rule_explanation?.items) ? phishingResult.rule_explanation.items : [];

    const sortedModelItems = [...phModelItems].sort((a, b) => Math.abs(Number(b.contribution) || 0) - Math.abs(Number(a.contribution) || 0));
    const maxAbsPhContribution = sortedModelItems.reduce((m, it) => Math.max(m, Math.abs(Number(it?.contribution) || 0)), 0);
    const sortedRuleItems = [...phRuleItems].sort((a, b) => (Number(b.rule_points) || 0) - (Number(a.rule_points) || 0));

    const dfFallbackTag = item => {
      if (!item?.scope) return 'Ảnh & video';
      const scoped = State.mediaItems.find(m => m.id === item.scope) || { id: item.scope };
      return getMediaDisplayName(scoped);
    };

    const isRiskItem = item => (
      item?.explanation_type === 'heuristic_rule'
      || Number(item?.rule_points) > 0
      || (Number.isFinite(item?.contribution) && Number(item.contribution) >= 0)
    );
    const candidateGroups = [
      ...dfItems.slice(0, 2).map((item, idx) => ({ item, tag: 'Ghi nhận', source: dfFallbackTag(item), risk: isRiskItem(item), rank: idx, maxAbs: 0 })),
      ...sortedRuleItems.slice(0, 2).map((item, idx) => ({ item, tag: 'Dấu hiệu cảnh báo', source: 'Trang web', risk: true, rank: idx, maxAbs: 0 })),
      ...sortedModelItems.slice(0, 2).map((item, idx) => ({ item, tag: 'Ghi nhận', source: 'Trang web', risk: isRiskItem(item), rank: idx, maxAbs: maxAbsPhContribution })),
    ];
    candidateGroups.sort((a, b) => (a.rank - b.rank) || (Number(b.risk) - Number(a.risk)));
    const highlights = candidateGroups
      .slice(0, 3)
      .map(entry => renderHighlight(entry.item, entry.tag, entry.source, entry.maxAbs));

    const totalAvailable = dfItems.length + phModelItems.length + phRuleItems.length;
    const joint = fusionResult?.multimodal_fusion;
    const isJointWarning = ['STRUCTURAL_CONVERGENCE', 'REVIEW_RELATIONAL_SUPPORT', 'BRANCH_CONVERGENCE', 'BRANCH_CONVERGENCE_NO_LINKED_ACTION'].includes(joint?.decision);
    const decisionNames = {
      STRUCTURAL_CONVERGENCE: 'Ảnh nghi giả được đặt gắn liền với nút bấm hoặc biểu mẫu quan trọng.',
      REVIEW_RELATIONAL_SUPPORT: 'Ảnh đáng ngờ nằm gần nút bấm hoặc biểu mẫu quan trọng, nên kiểm tra kỹ trước khi bấm.',
      BRANCH_CONVERGENCE: 'Cả trang web và ảnh đều có dấu hiệu bất thường.',
      BRANCH_CONVERGENCE_NO_LINKED_ACTION: 'Cả trang web và ảnh đều có dấu hiệu bất thường.',
    };
    const buildJointReasonCard = item => {
      const matchedMedia = State.mediaItems.find(m => m.id === item.media_id) || { id: item.media_id };
      const mediaTitle = item.media_id ? getMediaDisplayName(matchedMedia) : 'Ảnh';
      const score = item.deepfake_score == null ? '' : ` (${escapeHtml(String(item.deepfake_score))}/100)`;
      const actionLabel = item.action_text ? `“${escapeHtml(String(item.action_text))}”` : 'biểu mẫu hoặc nút quan trọng';
      let summary = '';
      if (item.deepfake_flag && item.sensitive_action_flag) {
        summary = `${escapeHtml(mediaTitle)}${score} có dấu hiệu giả mạo và nằm gần nút ${actionLabel}.`;
      } else if (item.deepfake_flag) {
        summary = `${escapeHtml(mediaTitle)}${score} có dấu hiệu giả mạo trên trang.`;
      } else if (item.sensitive_action_flag && item.page_phishing_flag) {
        summary = `${escapeHtml(mediaTitle)} nằm gần nút ${actionLabel} trên trang nghi ngờ lừa đảo.`;
      } else {
        summary = `${escapeHtml(mediaTitle)} nằm gần nút ${actionLabel}.`;
      }
      const tag = item.deepfake_flag && item.sensitive_action_flag
        ? '<span class="xai-tag xai-tag-risk">Cần cảnh giác</span>'
        : '<span class="xai-tag xai-tag-rule">Lưu ý</span>';
      return `<div class="xai-factor"><div class="xai-factor-header"><span class="xai-factor-name">${escapeHtml(mediaTitle)}</span>${tag}</div><div class="signal-desc">${summary}</div></div>`;
    };
    const flaggedEvidence = (joint?.media_evidence || []).filter(item => item.deepfake_flag || (item.page_phishing_flag && item.sensitive_action_flag));
    const jointCards = flaggedEvidence.slice(0, 2).map(buildJointReasonCard);
    const jointPanel = (joint?.method && isJointWarning)
      ? `<div class="detail-section multimodal-fusion-card"><div class="detail-section-title">Cảnh báo nội dung & nút bấm</div>`
      + `<div class="signal-desc">${escapeHtml(String(decisionNames[joint.decision] || 'Phát hiện dấu hiệu bất thường giữa nội dung và nút bấm trên trang.'))}</div>`
      + (jointCards.length ? `<div class="xai-factors" style="margin-top:6px">${jointCards.join('')}</div>` : '')
      + `</div>`
      : '';
    const statusParts = [];
    if (!dfItems.length && deepfakeResult?.explanation?.message) {
      const dfMsg = deepfakeResult.status === 'NO_DATA'
        ? 'Không tìm thấy ảnh khuôn mặt trên trang.'
        : localizeUiText(deepfakeResult.explanation.message);
      statusParts.push(`Ảnh & video: ${dfMsg}`);
    }
    if (!phModelItems.length && phishingResult?.model_explanation?.message) {
      const rawPhMsg = String(phishingResult.model_explanation.message || '');
      const phMsg = /^No configured (?:heuristic )?rule matched/i.test(rawPhMsg)
        ? 'Không phát hiện dấu hiệu lừa đảo theo quy tắc kiểm tra.'
        : localizeUiText(rawPhMsg);
      statusParts.push(`Trang web: ${phMsg}`);
    }

    const parts = [];
    if (highlights.length) {
      parts.push(highlights.join(''));
    } else if (statusParts.length) {
      parts.push(statusParts.map(msg => `<div class="signal-desc">${escapeHtml(msg)}</div>`).join(''));
    } else {
      parts.push('<div class="empty-detail-desc">Chưa có dấu hiệu bất thường nào cần lưu ý.</div>');
    }
    if (jointPanel) parts.push(jointPanel);
    if (highlights.length) {
      parts.push('<div class="xai-more-hint">Lưu ý: Mỗi dấu hiệu riêng lẻ cũng có thể xuất hiện trên website hợp lệ; kết quả dựa trên tổng hợp nhiều yếu tố.</div>');
    }
    if (totalAvailable > 3) {
      parts.push('<div class="xai-more-hint">Bấm “Chi tiết →” ở mỗi mục trên để xem đầy đủ.</div>');
    }
    container.innerHTML = parts.join('');
  },
};

function dedupeXaiItems(items = []) {
  const seenNames = new Set();
  const seenTokens = [];
  const out = [];
  for (const item of items) {
    const localizedName = localizeUiText(item?.name);
    if (!localizedName || seenNames.has(localizedName)) continue;
    const tokenMatch = /^(?:Từ khóa trong địa chỉ web|Mẫu ký tự trong địa chỉ|URL|Mẫu ký tự)\s*·\s*(.+)$/i.exec(localizedName);
    if (tokenMatch) {
      const tok = tokenMatch[1].trim().toLowerCase();
      const cleanTok = tok.replace(/[./]/g, '');
      if (cleanTok.length < 3 || (tok.endsWith('/') && !tok.startsWith('.') && cleanTok.length < 4)) continue;
      if (seenTokens.some(prev => tok.includes(prev) || prev.includes(tok))) continue;
      seenTokens.push(tok);
    }
    seenNames.add(localizedName);
    out.push(item);
  }
  return out;
}

function getFriendlyXaiEvidence(item) {
  const rawList = (item?.evidence || []).map(v => localizeUiText(v)).filter(Boolean);
  const first = rawList[0] || '';
  const isGenericLogit = !first || /^Đặc trưng này (?:làm tăng|giúp giảm) mức độ nghi ngờ/i.test(first);
  if (!isGenericLogit) return rawList;

  const name = localizeUiText(item?.name);
  const genericDescriptions = {
    'Số lượng mã JavaScript': 'Số lượng mã JavaScript điều khiển tương tác và hành vi xử lý trên trang.',
    'Tỷ lệ liên kết sang tên miền khác': 'Tỷ lệ liên kết dẫn người dùng sang các website khác ngoài tên miền hiện tại.',
    'Số lượng liên kết trên trang': 'Số lượng liên kết phản ánh mức độ điều hướng và cấu trúc của trang web.',
    'Số lượng phần tử bố cục trên trang': 'Số lượng thành phần giao diện giúp nhận biết trang dựng sơ sài hay hoàn chỉnh.',
    'Số lượng biểu mẫu nhập liệu': 'Số lượng biểu mẫu dùng để đăng nhập hoặc thu thập thông tin trên trang.',
    'Số lượng ô nhập dữ liệu': 'Số lượng ô nhập liệu dùng để người dùng điền thông tin.',
    'Số lượng ô nhập mật khẩu': 'Số lượng ô nhập mật khẩu xuất hiện trên trang.',
    'Số lượng khung nhúng (iframe)': 'Khung nhúng có thể tải nội dung từ một website khác vào trang hiện tại.',
    'Tỷ lệ biểu mẫu gửi ra tên miền khác': 'Biểu mẫu gửi dữ liệu sang tên miền khác có thể chuyển thông tin ra máy chủ ngoài.',
    'Độ dài nội dung văn bản': 'Lượng văn bản hiển thị trên trang (trang giả mạo thường có ít nội dung xác thực).',
    'Nội dung văn bản hiển thị': 'Mức độ đầy đủ của nội dung văn bản hiển thị trên trang.',
    'Độ dài địa chỉ web': 'Độ dài đường dẫn URL (đường dẫn quá dài đôi khi dùng để che giấu tên miền thật).',
    'Độ dài tên miền': 'Độ dài tên miền chính của trang web.',
    'Độ dài đường dẫn trang': 'Độ dài phần đường dẫn phía sau tên miền.',
    'Độ dài tham số trên địa chỉ': 'Độ dài phần tham số đi kèm sau dấu hỏi (?) trên địa chỉ web.',
    'Số dấu chấm trong địa chỉ': 'Số dấu chấm phản ánh số cấp tên miền phụ trong địa chỉ web.',
    'Số dấu gạch nối trong địa chỉ': 'Số dấu gạch nối (-) trong địa chỉ web.',
    'Tỷ lệ chữ số trong địa chỉ': 'Tỷ lệ chữ số xuất hiện trong địa chỉ web.',
    'Ký tự @ trong địa chỉ web': 'Ký tự @ trong địa chỉ web có thể gây nhầm lẫn về tên miền đích.',
    'Dùng địa chỉ IP thay tên miền': 'Trang dùng trực tiếp dãy số IP thay cho tên miền thông thường.',
    'Kết nối bảo mật HTTPS': 'Trạng thái mã hóa đường truyền HTTPS của trang web.',
  };
  if (genericDescriptions[name]) return [genericDescriptions[name]];
  const tokenMatch = /^(?:Từ khóa trong địa chỉ web|Mẫu ký tự trong địa chỉ|Từ khóa trên trang)\s*·\s*(.+)$/i.exec(name);
  if (tokenMatch) {
    return [`Thành phần “${tokenMatch[1]}” là dấu hiệu mô hình ghi nhận trong nội dung hoặc địa chỉ trang.`];
  }
  return rawList;
}

function getContributionStrength(absValue, maxAbs) {
  if (!Number.isFinite(absValue) || !Number.isFinite(maxAbs) || maxAbs <= 0) return null;
  const ratio = absValue / maxAbs;
  if (ratio >= 0.65) return { label: 'mạnh', cls: 'strength-strong' };
  if (ratio >= 0.30) return { label: 'vừa', cls: 'strength-medium' };
  return { label: 'nhẹ', cls: 'strength-low' };
}

function formatXaiBadge(item, fallbackTag = '', maxAbsContribution = 0) {
  if (Number.isFinite(item?.contribution)) {
    const val = Number(item.contribution);
    const strength = getContributionStrength(Math.abs(val), maxAbsContribution);
    const suffix = strength ? ` (${strength.label})` : '';
    const strengthCls = strength ? ` ${strength.cls}` : '';
    return val >= 0
      ? `<span class="xai-tag xai-tag-risk${strengthCls}">Tăng nghi ngờ${suffix}</span>`
      : `<span class="xai-tag xai-tag-safe${strengthCls}">Giảm nghi ngờ${suffix}</span>`;
  }
  if (item?.explanation_type === 'heuristic_rule' || Number.isFinite(item?.rule_points)) {
    return '<span class="xai-tag xai-tag-rule">Dấu hiệu cảnh báo</span>';
  }
  if (fallbackTag) {
    return `<span class="xai-tag xai-tag-info">${escapeHtml(fallbackTag)}</span>`;
  }
  return '';
}

// ============================================================
// CHROME API SAFE HELPERS (Tương thích cả Extension & Preview)
// ============================================================
async function safeGetActiveTab() {
  try {
    if (typeof chrome !== 'undefined' && chrome.tabs && chrome.tabs.query) {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.url) return tab;
    }
  } catch (e) {
    console.warn('[AI Web] chrome.tabs not available, using fallback:', e);
  }
  return { id: null, url: '' };
}

async function safeStorageGet(key) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.get(key);
    }
  } catch (e) { }
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : {};
  } catch (e) { return {}; }
}

async function safeStorageSet(data) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.set(data);
    }
  } catch (e) { }
  try {
    for (const [k, v] of Object.entries(data)) {
      localStorage.setItem(k, JSON.stringify(v));
    }
  } catch (e) { }
}

// ============================================================
// DEEPFAKE DETAIL VIEW
// ============================================================
const MAX_SCAN_IMAGES = 10;
const MAX_FULL_SCAN_IMAGES = 5;
const MAX_VIDEO_SECONDS = 120;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
}

function getMediaIndexSuffix(id) {
  const match = /_(\d+)$/.exec(String(id || ''));
  return match ? ` #${Number(match[1]) + 1}` : '';
}

function resolveMediaItem(item) {
  if (!item?.id || !Array.isArray(State.mediaItems)) return item;
  const live = State.mediaItems.find(m => m.id === item.id);
  return live ? { ...live, ...item, alt: item.alt || live.alt, title: item.title || live.title, thumbnail: item.thumbnail || live.thumbnail, src: (item.src && item.src !== item.id) ? item.src : live.src } : item;
}

function getMediaDisplayName(rawItem) {
  const item = resolveMediaItem(rawItem);
  const fallback = item?.type === 'video' || item?.type === 'video_embed' ? 'Video' : 'Ảnh';
  const indexSuffix = getMediaIndexSuffix(item?.id);
  const label = String(item?.alt || item?.title || item?.name || '').trim();
  if (label && !/^(?:https?:)?\/\//i.test(label) && !/^(?:image|img|photo|video|thumbnail|picture)$/i.test(label)) {
    return label;
  }

  let source = String(item?.src || '').trim();
  if (!source || source === item?.id) return `${fallback}${indexSuffix || ''}`;
  try {
    const url = new URL(source, document.baseURI);
    if (url.protocol === 'data:') return `${fallback} nhúng${indexSuffix}`;
    if (url.protocol === 'blob:') return `${fallback} đang phát${indexSuffix}`;
    const wrappedUrl = url.searchParams.get('url') || url.searchParams.get('src');
    if (wrappedUrl && /^https?:\/\//i.test(wrappedUrl)) {
      try { source = new URL(wrappedUrl).pathname; } catch { source = wrappedUrl; }
    } else {
      source = url.pathname;
    }
    const lastSegment = source.split('/').filter(Boolean).pop();
    if (lastSegment) {
      let decoded = lastSegment;
      try { decoded = decodeURIComponent(lastSegment); } catch { /* keep raw */ }
      if (/^[a-f0-9_-]{28,}(?:\.[a-z0-9]+)?$/i.test(decoded)) {
        return `${fallback}${indexSuffix} (${decoded.slice(0, 12)}…)`;
      }
      return decoded;
    }
    return `${url.hostname}${indexSuffix}` || `${fallback}${indexSuffix}`;
  } catch {
    const lastSegment = source.split(/[?#]/, 1)[0].split(/[\\/]/).filter(Boolean).pop();
    return lastSegment || `${fallback}${indexSuffix}`;
  }
}

function formatDuration(seconds, forceHours = false) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Không rõ thời lượng';
  const total = Math.floor(seconds);
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0 || forceHours) {
    return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function parseDurationInput(raw) {
  const text = String(raw || '').trim().replace(/s$/i, '');
  if (!text) return NaN;
  if (/^\d+(?:\.\d+)?$/.test(text)) {
    return Number(text);
  }
  const parts = text.split(':');
  if (parts.length < 2 || parts.length > 3 || parts.some(part => !/^\d+$/.test(part))) {
    return NaN;
  }
  if (parts.length === 2) {
    const mins = Number(parts[0]);
    const secs = Number(parts[1]);
    if (secs >= 60) return NaN;
    return mins * 60 + secs;
  }
  const hrs = Number(parts[0]);
  const mins = Number(parts[1]);
  const secs = Number(parts[2]);
  if (mins >= 60 || secs >= 60) return NaN;
  return hrs * 3600 + mins * 60 + secs;
}

async function sendPageMessage(tabId, message, pageUrl = State.currentUrl) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {
    throw new Error('Không thể kết nối tới tab hiện tại để lấy dữ liệu trang.');
  }
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch (firstError) {
    const url = String(pageUrl || '');
    if (/^(chrome|edge|about|devtools|chrome-extension|view-source):/i.test(url)) {
      throw new Error('Chrome chặn extension đọc trang hệ thống. Hãy mở một trang web HTTP/HTTPS rồi thử lại.');
    }
    if (url.startsWith('file://')) {
      throw new Error('Hãy bật “Allow access to file URLs” trong chrome://extensions cho extension này rồi thử lại.');
    }
    if (!chrome.scripting?.executeScript) {
      throw new Error('Content script chưa sẵn sàng. Hãy tải lại trang và extension rồi thử lại.');
    }
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files: ['content/content_script.js'] });
      return await chrome.tabs.sendMessage(tabId, message);
    } catch (injectError) {
      throw new Error(`Không thể đọc nội dung tab. Hãy tải lại trang hoặc kiểm tra quyền truy cập của extension. ${injectError.message || firstError.message || ''}`.trim());
    }
  }
}

async function discoverMedia(sourceTab = null) {
  const tab = sourceTab || (State.scannerTabMode && State.currentTabId && chrome.tabs?.get
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab());
  State.currentUrl = tab.url || State.currentUrl;
  State.currentTabId = tab.id || null;
  const response = await sendPageMessage(tab.id, { action: 'getMediaItems' }, tab.url);
  const items = Array.isArray(response?.media) ? response.media : [];
  await Promise.all(items.filter(item => item.type === 'video').map(async item => {
    try {
      const metadata = await sendPageMessage(tab.id, { action: 'getVideoMetadata', id: item.id }, tab.url);
      if (metadata?.ok) Object.assign(item, metadata);
    } catch { /* Keep the video listed with unknown duration. */ }
  }));
  return items;
}

async function collectPageScanInput(tab = null) {
  const activeTab = tab || await safeGetActiveTab();
  const payload = await sendPageMessage(activeTab.id, { action: 'getPageScanInput' }, activeTab.url);
  return payload || { url: activeTab.url || State.currentUrl, content: '', dom: {} };
}

async function persistMediaResults() {
  if (!State.currentTabId) return;
  await safeStorageSet({
    [`media_scan_v2_${State.currentTabId}`]: {
      url: State.currentUrl,
      results: Object.fromEntries(State.mediaResults),
      imageRegions: Object.fromEntries(State.imageRegions),
      ts: Date.now(),
    },
  });
}

const MEDIA_SCAN_HANDOFF_PREFIX = 'media_scan_handoff_';

async function openPersistentMediaScanner(mode, selectedIds, segment = null) {
  if (typeof chrome === 'undefined' || !chrome.tabs?.create || !chrome.storage?.session) {
    throw new Error('Trình duyệt không hỗ trợ lưu phiên quét qua popup.');
  }
  if (!State.currentTabId || !State.currentUrl) {
    throw new Error('Không xác định được trang nguồn của media đã chọn.');
  }
  const handoffId = globalThis.crypto?.randomUUID?.() || `${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;
  await chrome.storage.session.set({
    [key]: {
      tabId: State.currentTabId,
      url: State.currentUrl,
      mode,
      selectedIds,
      segment,
      imageRegions: mode === 'image'
        ? Object.fromEntries(selectedIds.filter(id => State.imageRegions.has(id)).map(id => [id, State.imageRegions.get(id)]))
        : {},
      createdAt: Date.now(),
    }
  });
  const target = chrome.runtime.getURL(`popup/popup.html?mediaScanHandoff=${encodeURIComponent(handoffId)}`);
  try {
    await chrome.tabs.create({ url: target, active: true });
  } catch (error) {
    await chrome.storage.session.remove(key);
    throw error;
  }
}

async function consumeMediaScanHandoff(handoffId) {
  if (!handoffId || !chrome?.storage?.session) return null;
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;
  const stored = await chrome.storage.session.get(key);
  await chrome.storage.session.remove(key);
  const handoff = stored[key];
  if (!handoff || Date.now() - Number(handoff.createdAt || 0) > 5 * 60 * 1000) return null;
  return handoff;
}

async function getCurrentExtensionTab() {
  const current = await chrome.tabs.getCurrent();
  if (current?.id) return current;
  const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
  return active || null;
}

function setMediaMode(mode) {
  if (State.isScanning) return;
  if (mode === 'video' && State.selectedImages.size) State.selectedImages.clear();
  if (mode === 'image') State.selectedVideo = null;
  State.mediaMode = mode;
  State.mediaFilter = '';
  State.mediaNotice = '';
  renderMediaScanner();
}

function isNormalizedImageRegion(region) {
  if (!region || typeof region !== 'object') return false;
  const values = ['x', 'y', 'width', 'height'].map(key => Number(region[key]));
  if (!values.every(Number.isFinite)) return false;
  const [x, y, width, height] = values;
  return x >= 0 && y >= 0 && width > 0 && height > 0
    && x + width <= 1.000001 && y + height <= 1.000001;
}

function isMediaItemPendingScan(item) {
  if (!item || item.type !== 'image') return false;
  const existingResult = State.mediaResults.get(item.id);
  const currentStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(existingResult);
  if (!existingResult || ['failed', 'cancelled', 'queued'].includes(currentStatus)) return true;
  return !sameImageRegion(State.imageRegions.get(item.id) || null, existingResult.selected_region || null);
}

function getSelectedPendingImageCount() {
  return State.mediaItems.filter(item => State.selectedImages.has(item.id) && isMediaItemPendingScan(item)).length;
}

function toggleImageSelection(id, checked, inputEl = null) {
  if (State.isScanning) return;
  const targetItem = State.mediaItems.find(item => item.id === id);
  const targetNeedsScan = isMediaItemPendingScan(targetItem);
  if (checked && targetNeedsScan && getSelectedPendingImageCount() >= MAX_SCAN_IMAGES) {
    if (inputEl) inputEl.checked = false;
    const notice = document.getElementById('mediaLimitMessage');
    if (notice) {
      notice.textContent = 'Bạn chỉ có thể quét tối đa 10 ảnh mới trong một lần quét. Vui lòng bỏ chọn bớt trước khi chọn thêm.';
    } else {
      renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh mới trong một lần quét. Vui lòng bỏ chọn bớt trước khi chọn thêm.');
    }
    return;
  }
  if (checked) {
    State.selectedImages.add(id);
    State.selectedVideo = null;
    State.mediaMode = 'image';
  } else {
    State.selectedImages.delete(id);
  }
  const container = document.getElementById('deepfakeDetailContent');
  const card = inputEl?.closest('.scanner-media-card') || container?.querySelector(`[data-media-id="${CSS.escape(id)}"]`)?.closest('.scanner-media-card');
  const toolbarCount = container?.querySelector('.scanner-toolbar strong');
  const startBtn = document.getElementById('startMediaScan');
  if (card && toolbarCount && startBtn) {
    card.classList.toggle('selected', checked);
    if (inputEl) inputEl.checked = checked;
    const pendingCount = getSelectedPendingImageCount();
    toolbarCount.textContent = pendingCount > 0 ? `Chờ quét ${pendingCount}/10 ảnh` : `Đã chọn ${State.selectedImages.size} ảnh`;
    startBtn.disabled = !State.selectedImages.size;
    startBtn.textContent = pendingCount > 0 ? `Quét ${pendingCount} ảnh đã chọn` : 'Quét ảnh đã chọn';
    const notice = document.getElementById('mediaLimitMessage');
    if (notice && !State.mediaNotice) notice.textContent = '';
    const failedSelectedCount = State.mediaItems.filter(item => item.type === 'image' && State.selectedImages.has(item.id)
      && (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;
    let retryBtn = document.getElementById('retryFailedImages');
    if (failedSelectedCount > 0) {
      if (!retryBtn) {
        retryBtn = document.createElement('button');
        retryBtn.className = 'scanner-retry';
        retryBtn.id = 'retryFailedImages';
        retryBtn.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));
        startBtn.parentElement?.appendChild(retryBtn);
      }
      retryBtn.textContent = `Quét lại ${failedSelectedCount} ảnh lỗi`;
    } else if (retryBtn) {
      retryBtn.remove();
    }
    return;
  }
  renderMediaScanner();
}

function mediaResultStatus(result) {
  if (!result) return 'queued';
  if (result.status === 'MODEL_NOT_CONFIGURED') return 'model_not_configured';
  if (result.status === 'MOCK') return 'mock';
  if (result.status === 'MODEL_ERROR') return 'failed';
  if (result.status === 'NO_DATA') return 'inconclusive';
  if (result.status === 'CANCELLED') return 'cancelled';
  if (result.status === 'PROCESSING') return 'analyzing';
  if (result.status === 'PARTIAL') return 'inconclusive';
  if (result.error && result.deepfake_score == null) return /hủy|cancel/i.test(result.error) ? 'cancelled' : 'failed';
  if (result.error && Number(result.deepfake_score) === 0) return 'failed';
  if (result.face_detected === false) return 'inconclusive';
  if (result.status === 'COMPLETED' && (typeof result.deepfake_score !== 'number' || !Number.isFinite(result.deepfake_score)
    || !['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type))) return 'inconclusive';
  if (result.error) return 'inconclusive';
  return 'completed';
}

const MEDIA_STATUS_LABELS = {
  queued: 'Đang chờ', preparing: 'Đang chuẩn bị', extracting: 'Đang lấy khung hình',
  uploading: 'Đang gửi dữ liệu', analyzing: 'Đang phân tích', completed: 'Hoàn thành',
  failed: 'Thất bại', cancelled: 'Đã hủy', skipped: 'Đã bỏ qua', inconclusive: 'Chưa đủ điều kiện kết luận',
  model_not_configured: 'Bộ phân tích chưa sẵn sàng', mock: 'Dữ liệu thử nghiệm',
};

function startMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaStartedAt = Date.now();
  State.mediaTimer = setInterval(() => {
    const el = document.getElementById('mediaElapsed');
    if (el && State.mediaStartedAt) el.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }, 250);
}

function stopMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaTimer = null;
}

function updateImageQueueProgress() {
  const ids = State.mediaQueueIds;
  const completed = ids.filter(id => State.mediaStatuses.get(id) === 'completed').length;
  const inconclusive = ids.filter(id => State.mediaStatuses.get(id) === 'inconclusive').length;
  const failed = ids.filter(id => State.mediaStatuses.get(id) === 'failed').length;
  const cancelled = ids.filter(id => State.mediaStatuses.get(id) === 'cancelled').length;
  const notConfigured = ids.filter(id => State.mediaStatuses.get(id) === 'model_not_configured').length;
  const mocked = ids.filter(id => State.mediaStatuses.get(id) === 'mock').length;
  const active = State.mediaActiveId ? 1 : 0;
  const settled = completed + inconclusive + failed + cancelled + notConfigured + mocked;
  const remaining = Math.max(0, ids.length - settled - active);
  const percent = ids.length ? Math.round((settled / ids.length) * 100) : 0;
  const current = State.mediaActiveId ? State.mediaItems.find(item => item.id === State.mediaActiveId) : null;
  const errNote = failed > 0 ? ` · ${failed} lỗi` : '';
  State.mediaProgress = current
    ? `Đang kiểm tra ${getMediaDisplayName(current)} (${settled}/${ids.length} · ${percent}%${errNote})`
    : `Đang kiểm tra ảnh (${settled}/${ids.length} · ${percent}%${errNote})`;
}

function summarizeFaceExplanation(item, score, scopedEntries = []) {
  const faceCount = Number(item?.face_count) || (Array.isArray(item?.face_findings) ? item.face_findings.length : 0);
  const facePart = faceCount > 1
    ? `Ảnh có ${faceCount} khuôn mặt (lấy mức nghi ngờ cao nhất).`
    : faceCount === 1
      ? 'Đã kiểm tra 1 khuôn mặt trong ảnh.'
      : '';
  if (score !== null && Number.isFinite(score)) {
    const lvl = getRiskLevel(score);
    const verdictPart = lvl === 'danger'
      ? 'Phát hiện dấu hiệu bất thường hoặc chỉnh sửa rõ rệt.'
      : lvl === 'warning'
        ? 'Có một vài dấu hiệu cần chú ý, nên kiểm chứng thêm nguồn ảnh.'
        : 'Khuôn mặt trông tự nhiên, chưa thấy dấu hiệu chỉnh sửa rõ rệt.';
    return [facePart, verdictPart].filter(Boolean).join(' ');
  }
  const rawTexts = (scopedEntries || []).flatMap(entry => entry.evidence || []).map(v => localizeUiText(v)).filter(Boolean);
  return rawTexts[0] || '';
}

let activeImageCrop = null;
let imageCropLoadToken = 0;

function closeImageRegionDialog() {
  imageCropLoadToken += 1;
  const dialog = document.getElementById('imageRegionDialog');
  const image = document.getElementById('imageRegionSource');
  const crop = activeImageCrop;
  activeImageCrop = null;
  if (crop?.bitmap && typeof crop.bitmap.close === 'function') crop.bitmap.close();
  if (crop?.objectUrl) URL.revokeObjectURL(crop.objectUrl);
  if (image) image.removeAttribute('src');
  if (dialog) dialog.hidden = true;
}

function drawImageRegionBox(selection) {
  const box = document.getElementById('imageRegionSelection');
  const stage = document.getElementById('imageRegionStage');
  if (!box || !stage || !selection) {
    if (box) box.hidden = true;
    return;
  }
  const bounds = stage.getBoundingClientRect();
  box.style.left = `${selection.x * bounds.width}px`;
  box.style.top = `${selection.y * bounds.height}px`;
  box.style.width = `${selection.width * bounds.width}px`;
  box.style.height = `${selection.height * bounds.height}px`;
  box.hidden = false;
  const image = document.getElementById('imageRegionSource');
  const hint = document.getElementById('imageRegionHint');
  if (hint) {
    hint.textContent = `Vùng chọn: ${Math.round(selection.width * (image?.naturalWidth || 0))} × ${Math.round(selection.height * (image?.naturalHeight || 0))} px. Kéo lại nếu muốn đổi vùng.`;
  }
}

async function openImageRegionSelector(mediaId) {
  if (State.isScanning) return;
  const item = State.mediaItems.find(entry => entry.id === mediaId && entry.type === 'image');
  if (!item) return;
  if (!State.selectedImages.has(item.id) && State.selectedImages.size >= MAX_SCAN_IMAGES) {
    renderMediaScanner('Đã chọn đủ 10 ảnh. Bỏ chọn một ảnh trước khi chọn vùng cho ảnh khác.');
    return;
  }

  closeImageRegionDialog();
  const loadToken = imageCropLoadToken;
  const dialog = document.getElementById('imageRegionDialog');
  const image = document.getElementById('imageRegionSource');
  const hint = document.getElementById('imageRegionHint');
  const apply = document.getElementById('applyImageRegion');
  document.getElementById('imageRegionTitle').textContent = getMediaDisplayName(item) || 'Chọn vùng cần quét';
  hint.textContent = 'Đang tải ảnh…';
  apply.disabled = true;
  dialog.hidden = false;

  try {
    const response = await fetch(item.src, { credentials: 'omit', cache: 'no-store' });
    if (!response.ok) throw new Error(`Không tải được ảnh (HTTP ${response.status}).`);
    const imageBlob = await response.blob();
    const bitmap = await createImageBitmap(imageBlob);
    const objectUrl = URL.createObjectURL(imageBlob);
    if (loadToken !== imageCropLoadToken) {
      bitmap.close();
      URL.revokeObjectURL(objectUrl);
      return;
    }
    image.src = objectUrl;
    await image.decode();
    if (loadToken !== imageCropLoadToken) {
      bitmap.close();
      URL.revokeObjectURL(objectUrl);
      return;
    }
    const savedRegion = State.imageRegions.get(item.id) || State.mediaResults.get(item.id)?.selected_region;
    activeImageCrop = {
      item, bitmap, objectUrl,
      selection: isNormalizedImageRegion(savedRegion) ? savedRegion : null, dragStart: null,
    };
    document.getElementById('clearImageRegion').disabled = !activeImageCrop.selection;
    hint.textContent = `Kéo chuột trên ảnh để khoanh vùng. Ảnh gốc ${bitmap.width} × ${bitmap.height} px; chỉ vùng khoanh sẽ được gửi để phân tích.`;
    if (activeImageCrop.selection) {
      drawImageRegionBox(activeImageCrop.selection);
      apply.disabled = false;
    } else {
      document.getElementById('imageRegionSelection').hidden = true;
      apply.disabled = true;
    }
  } catch (error) {
    if (loadToken !== imageCropLoadToken) return;
    closeImageRegionDialog();
    renderMediaScanner(`Không mở được ảnh để chọn vùng: ${error.message}`);
  }
}

function imageRegionPointerPosition(event) {
  const stage = document.getElementById('imageRegionStage');
  const bounds = stage.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(bounds.width, event.clientX - bounds.left)) / Math.max(1, bounds.width),
    y: Math.max(0, Math.min(bounds.height, event.clientY - bounds.top)) / Math.max(1, bounds.height),
  };
}

async function createCroppedMediaItem(item, region) {
  if (!isNormalizedImageRegion(region)) throw new Error('Vùng ảnh đã chọn không hợp lệ.');
  const response = await fetch(item.src, { credentials: 'omit', cache: 'no-store' });
  if (!response.ok) throw new Error(`Không tải được ảnh để cắt vùng (HTTP ${response.status}).`);
  const bitmap = await createImageBitmap(await response.blob());
  try {
    const left = Math.min(bitmap.width - 1, Math.floor(region.x * bitmap.width));
    const top = Math.min(bitmap.height - 1, Math.floor(region.y * bitmap.height));
    const cropWidth = Math.max(1, Math.min(bitmap.width - left, Math.round(region.width * bitmap.width)));
    const cropHeight = Math.max(1, Math.min(bitmap.height - top, Math.round(region.height * bitmap.height)));
    let scale = Math.min(1, 1600 / Math.max(cropWidth, cropHeight));
    let dataUrl = '';
    for (let attempt = 0; attempt < 10; attempt += 1) {
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(cropWidth * scale));
      canvas.height = Math.max(1, Math.round(cropHeight * scale));
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Không khởi tạo được vùng cắt ảnh.');
      context.fillStyle = '#fff';
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(bitmap, left, top, cropWidth, cropHeight, 0, 0, canvas.width, canvas.height);
      dataUrl = canvas.toDataURL('image/jpeg', attempt < 4 ? 0.86 - attempt * 0.08 : 0.58);
      if (dataUrl.length <= 1_900_000) {
        return { ...item, analysis_data_url: dataUrl, width: canvas.width, height: canvas.height };
      }
      if (attempt >= 3) scale *= 0.8;
    }
    throw new Error('Vùng ảnh vẫn quá lớn sau khi nén. Hãy chọn vùng nhỏ hơn.');
  } finally {
    bitmap.close();
  }
}

function bindImageRegionControls() {
  const stage = document.getElementById('imageRegionStage');
  stage?.addEventListener('pointerdown', event => {
    if (!activeImageCrop || event.button !== 0) return;
    event.preventDefault();
    stage.setPointerCapture(event.pointerId);
    activeImageCrop.dragStart = imageRegionPointerPosition(event);
    activeImageCrop.selection = null;
    document.getElementById('imageRegionSelection').hidden = true;
    document.getElementById('applyImageRegion').disabled = true;
    document.getElementById('imageRegionHint').textContent = 'Đang khoanh vùng…';
  });
  stage?.addEventListener('pointermove', event => {
    if (!activeImageCrop?.dragStart) return;
    const end = imageRegionPointerPosition(event);
    const start = activeImageCrop.dragStart;
    const selection = {
      x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),
      width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),
    };
    drawImageRegionBox(selection);
  });
  const finishSelection = event => {
    if (!activeImageCrop?.dragStart) return;
    const end = imageRegionPointerPosition(event);
    const start = activeImageCrop.dragStart;
    activeImageCrop.dragStart = null;
    const selection = {
      x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),
      width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),
    };
    const bounds = stage.getBoundingClientRect();
    if (selection.width * bounds.width < 12 || selection.height * bounds.height < 12) {
      activeImageCrop.selection = null;
      drawImageRegionBox(null);
      document.getElementById('applyImageRegion').disabled = true;
      document.getElementById('imageRegionHint').textContent = 'Vùng quá nhỏ. Kéo để chọn một vùng lớn hơn.';
      return;
    }
    activeImageCrop.selection = selection;
    drawImageRegionBox(selection);
    document.getElementById('applyImageRegion').disabled = false;
  };
  stage?.addEventListener('pointerup', finishSelection);
  stage?.addEventListener('pointercancel', finishSelection);
  document.getElementById('cancelImageRegion')?.addEventListener('click', closeImageRegionDialog);
  document.getElementById('imageRegionDialog')?.addEventListener('click', event => {
    if (event.target.id === 'imageRegionDialog') closeImageRegionDialog();
  });
  document.getElementById('applyImageRegion')?.addEventListener('click', async () => {
    if (!activeImageCrop?.selection) return;
    const { item, selection } = activeImageCrop;
    if (!State.selectedImages.has(item.id) && getSelectedPendingImageCount() >= MAX_SCAN_IMAGES) {
      closeImageRegionDialog();
      renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh mới trong một lần quét. Bỏ chọn bớt trước khi thêm ảnh này.');
      return;
    }
    State.imageRegions.set(item.id, selection);
    State.selectedImages.add(item.id);
    State.selectedVideo = null;
    State.mediaMode = 'image';
    State.mediaResults.delete(item.id);
    State.mediaStatuses.delete(item.id);
    await persistMediaResults();
    closeImageRegionDialog();
    renderMediaScanner('Đã thêm ảnh vào danh sách. Khi quét, chỉ vùng bạn khoanh sẽ được gửi để kiểm tra.');
    showToast('Đã lưu vùng ảnh đã chọn', 'success');
  });
  document.getElementById('clearImageRegion')?.addEventListener('click', async () => {
    if (!activeImageCrop) return;
    const id = activeImageCrop.item.id;
    State.imageRegions.delete(id);
    State.mediaResults.delete(id);
    State.mediaStatuses.delete(id);
    await persistMediaResults();
    closeImageRegionDialog();
    renderMediaScanner('Đã bỏ vùng chọn; ảnh sẽ được quét toàn bộ nếu đang được chọn.');
    showToast('Đã bỏ vùng chọn ảnh', 'info');
  });
}

async function createCroppedMediaItemForScan(item) {
  const region = State.imageRegions.get(item.id);
  return region ? createCroppedMediaItem(item, region) : item;
}

function renderVideoFrameFindings(frameFindings, mediaName) {
  if (!Array.isArray(frameFindings) || !frameFindings.length) return '';
  return `<div class="scanner-frame-list">${frameFindings.map((frame, idx) => {
    const hasScore = frame.status === 'COMPLETED' && Number.isFinite(Number(frame.score));
    const frameScore = hasScore
      ? `${escapeHtml(getClassificationLabel(frame.classification))} · ${Number(frame.score).toFixed(1)}/100`
      : escapeHtml(getPipelineStatusLabel(frame.status || 'NO_DATA'));
    const frameFaces = Array.isArray(frame.face_findings) && frame.face_findings.length
      ? frame.face_findings.map(face => {
        const fScore = Number.isFinite(face.deepfake_score)
          ? `${escapeHtml(getClassificationLabel(face.classification))} · ${Number(face.deepfake_score).toFixed(1)}/100`
          : 'Chưa có điểm';
        const hm = (face.artifacts || []).find(v => typeof v === 'string' && v.startsWith('data:image/'));
        const cap = `${mediaName} · Khung hình ${idx + 1} (${Number(frame.timestamp_seconds).toFixed(2)}s) · Mặt ${Number(face.face_index)} · ${fScore}`;
        const camTitle = `Grad-CAM · màu ấm biểu thị vùng đóng góp dương cho nhãn ${getClassificationLabel(face.classification)}`;
        return `<div class="scanner-face-result"><strong>Mặt ${Number(face.face_index)} · ${fScore}</strong>${hm ? `<img class="gradcam-zoomable" src="${escapeHtml(hm)}" data-zoom-caption="${escapeHtml(cap)}" alt="Grad-CAM khuôn mặt ${Number(face.face_index)} · ${escapeHtml(getClassificationLabel(face.classification))}" title="${escapeHtml(camTitle)} · bấm để phóng to" />` : ''}</div>`;
      }).join('')
      : (() => {
        const hm = (frame.artifacts || []).find(v => typeof v === 'string' && v.startsWith('data:image/'));
        if (!hm) return '';
        const cap = `${mediaName} · Khung hình ${idx + 1} (${Number(frame.timestamp_seconds).toFixed(2)}s) · ${frameScore}`;
        const camTitle = `Grad-CAM · màu ấm biểu thị vùng đóng góp dương cho nhãn ${getClassificationLabel(frame.classification)}`;
        return `<img class="gradcam-zoomable" src="${escapeHtml(hm)}" data-zoom-caption="${escapeHtml(cap)}" alt="Grad-CAM khung hình ${idx + 1} · ${escapeHtml(getClassificationLabel(frame.classification))}" title="${escapeHtml(camTitle)} · bấm để phóng to" />`;
      })();
    const frameXai = (frame.explanation?.items || []).map(entry =>
      `<small class="scanner-xai"><strong>${escapeHtml(localizeUiText(entry.name))}</strong>${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(v => escapeHtml(localizeUiText(v))).join(' | ')}` : ''}</small>`
    ).join('');
    const preds = renderModelPredictions(frame.model_predictions);
    const predsToggle = preds ? `<details class="tech-details"><summary>Chi tiết các bộ phân tích</summary>${preds}</details>` : '';
    return `<div class="scanner-frame-card"><div class="scanner-frame-head"><strong>Khung hình ${idx + 1} · ${Number(frame.timestamp_seconds).toFixed(2)}s</strong><span class="scanner-frame-score ${hasScore && String(frame.classification || '').toUpperCase() === 'DEEPFAKE' ? 'flagged' : ''}">${frameScore}</span></div>${frameXai}${frameFaces}${predsToggle}</div>`;
  }).join('')}</div>`;
}

function renderMediaScanner(message = '') {
  const container = document.getElementById('deepfakeDetailContent');
  const prevContainerScrollTop = container.scrollTop;
  const prevListScrollTop = container.querySelector('.scanner-list')?.scrollTop ?? 0;
  const prevPageScrollY = window.scrollY;
  const activeMediaId = document.activeElement?.dataset?.mediaId || null;
  const images = State.mediaItems.filter(item => item.type === 'image');
  const videos = State.mediaItems.filter(item => item.type === 'video' || item.type === 'video_embed');
  const activeItems = State.mediaMode === 'image' ? images : videos;
  const video = videos.find(item => item.id === State.selectedVideo);
  const chosenVideoDuration = video && Number.isFinite(video.duration) ? video.duration : 0;
  const videoStartValue = Number.isFinite(State.mediaSegment?.start) ? State.mediaSegment.start : 0;
  const videoEndValue = Number.isFinite(State.mediaSegment?.end) ? State.mediaSegment.end : Math.min(chosenVideoDuration, MAX_VIDEO_SECONDS);
  const failedSelectedCount = images.filter(item => State.selectedImages.has(item.id) &&
    (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;
  const supportedScoreTypes = ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'];
  const itemsMarkup = activeItems.map(item => {
    const selected = State.mediaMode === 'image' ? State.selectedImages.has(item.id) : State.selectedVideo === item.id;
    const result = State.mediaResults.get(item.id);
    const imageRegion = State.imageRegions.get(item.id) || result?.selected_region;
    const itemStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(result) || 'queued';
    const mediaName = getMediaDisplayName(item);
    const thumb = item.thumbnail ? `<img src="${escapeHtml(item.thumbnail)}" alt="" />` : `<span>${item.type === 'image' ? '\u25a7' : '\u25b6'}</span>`;
    const hasModelScore = result?.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
      && typeof result.deepfake_score === 'number' && Number.isFinite(result.deepfake_score);
    const resultSummary = !result ? '' : hasModelScore
      ? `${getClassificationLabel(result.classification)} (${result.deepfake_score.toFixed(1)}/100)${result.face_count > 0 ? ` · ${result.face_count} khuôn mặt` : ''}`
      : `${MEDIA_STATUS_LABELS[itemStatus] || itemStatus}: ${localizeUiText(result.error) || 'Chưa có điểm đánh giá.'}`;
    const status = result ? escapeHtml(resultSummary) :
      (item.type === 'video_embed' ? 'Video nhúng chưa được hỗ trợ' : item.type === 'image' && item.loaded === false ? 'Ảnh chưa tải xong' : State.mediaActiveId === item.id ? 'Đang phân tích' : State.isScanning && State.selectedImages.has(item.id) ? 'Đang chờ lượt quét' : 'Sẵn sàng');
    const dimensions = item.type === 'image' ? `${item.width || '?'} x ${item.height || '?'}` : formatDuration(item.duration);
    const searchText = `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase();
    return `<div class="scanner-media-entry"><label class="scanner-media-card ${selected ? 'selected' : ''}" data-search="${escapeHtml(searchText)}">
      <input type="checkbox" data-media-id="${escapeHtml(item.id)}" ${selected ? 'checked' : ''} ${(State.isScanning || item.type === 'video_embed') ? 'disabled' : ''} />
      <span class="scanner-thumb">${thumb}</span><span class="scanner-media-copy"><strong title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</strong><small>${escapeHtml(dimensions)} · ${status}</small>${imageRegion ? '<small class="scanner-region-state">Đang chọn quét vùng ảnh</small>' : ''}</span>
    </label>${item.type === 'image' ? `<button type="button" class="scanner-crop-button" data-crop-media-id="${escapeHtml(item.id)}" ${State.isScanning ? 'disabled' : ''}>${imageRegion ? 'Sửa vùng' : 'Chọn vùng'}</button>` : ''}</div>`;
  }).join('');
  const activeItemMap = new Map(activeItems.map(item => [item.id, item]));
  const completedResults = [...State.mediaResults.entries()]
    .map(([id, result]) => ({ item: activeItemMap.get(id), result }))
    .filter(entry => entry.item && entry.result);
  const resultPanel = completedResults.length ? `<section class="scanner-results" aria-live="polite">
    <h3>Kết quả quét · ${completedResults.length} ảnh/video</h3>
    ${completedResults.map(({ item, result }) => {
    const validScore = result.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
      && Number.isFinite(result.deepfake_score);
    const scoreView = validScore
      ? `<strong class="scanner-result-score score-${getRiskLevel(Number(result.deepfake_score))}">${escapeHtml(getClassificationLabel(result.classification))} · ${Number(result.deepfake_score).toFixed(1)}/100</strong>`
      : `<strong class="scanner-result-state">${escapeHtml(MEDIA_STATUS_LABELS[mediaResultStatus(result)] || result.status || 'Chưa kết luận')}</strong><small>${escapeHtml(localizeUiText(result.error) || 'Không có điểm phân tích cho mục này.')}</small>`;
    const mediaName = getMediaDisplayName(item);
    const hasFrames = Array.isArray(result.frame_findings) && result.frame_findings.length > 0;
    const frameViews = hasFrames ? renderVideoFrameFindings(result.frame_findings, mediaName) : '';
    const faceViews = hasFrames ? '' : (result.face_findings || []).map(face => {
      const faceScore = Number.isFinite(face.deepfake_score) ? `${escapeHtml(getClassificationLabel(face.classification))} · ${Number(face.deepfake_score).toFixed(1)}/100` : 'Chưa có điểm';
      const heatmap = (face.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));
      const caption = `${mediaName} · Mặt ${Number(face.face_index)} · ${faceScore}`;
      const camTitle = `Grad-CAM · màu ấm biểu thị vùng đóng góp dương cho nhãn ${getClassificationLabel(face.classification)}`;
      return `<div class="scanner-face-result"><strong>Mặt ${Number(face.face_index)} · ${faceScore}</strong>${heatmap ? `<img class="gradcam-zoomable" src="${escapeHtml(heatmap)}" data-zoom-caption="${escapeHtml(caption)}" alt="Grad-CAM khuôn mặt ${Number(face.face_index)} · ${escapeHtml(getClassificationLabel(face.classification))}" title="${escapeHtml(camTitle)} · bấm để phóng to" />` : ''}</div>`;
    }).join('');
    const reasonText = hasFrames ? '' : summarizeFaceExplanation(result, validScore ? Number(result.deepfake_score) : null, result.explanation?.items || []);
    const reasonHtml = reasonText ? `<small class="scanner-xai">${escapeHtml(reasonText)}</small>` : '';
    const xaiState = result.status === 'MOCK' ? 'Kết quả thử nghiệm, không phải đánh giá thật.'
      : (result.grad_cam_available && !hasFrames) ? 'Bấm vào ảnh vùng chú ý bên dưới để phóng to.'
        : '';
    const regionNote = result.selected_region ? '<small>Điểm này được tính trên vùng ảnh bạn đã khoanh.</small>' : '';
    return `<article class="scanner-result-item"><strong title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</strong>${scoreView}${regionNote}${reasonHtml}${xaiState ? `<small>${xaiState}</small>` : ''}${frameViews}${faceViews}</article>`;
  }).join('')}
  </section>` : '';
  const isLongVideo = chosenVideoDuration >= 3600;
  const timeFormatLabel = isLongVideo ? 'HH:MM:SS' : 'MM:SS';
  const videoRange = State.mediaMode === 'video' && video && video.type === 'video' ? `
    <div class="scanner-range">
      <label>Bắt đầu (${timeFormatLabel})<input id="videoStart" type="text" inputmode="numeric" placeholder="${isLongVideo ? '00:00:00' : '00:00'}" value="${escapeHtml(formatDuration(videoStartValue, isLongVideo))}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <label>Kết thúc (${timeFormatLabel})<input id="videoEnd" type="text" inputmode="numeric" placeholder="${isLongVideo ? '00:02:00' : '02:00'}" value="${escapeHtml(formatDuration(videoEndValue, isLongVideo))}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <div class="scanner-range-presets">
        <button type="button" data-video-preset="30" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''}>30 giây đầu</button>
        <button type="button" data-video-preset="60" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''}>1 phút đầu</button>
        <button type="button" data-video-preset="120" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''}>2 phút đầu</button>
      </div>
      <small id="videoRangeSummary"></small>
    </div>` : '';
  const pendingSelectedCount = getSelectedPendingImageCount();
  container.innerHTML = `<section class="scanner-panel">
    <p class="scanner-intro">Chọn ảnh hoặc nhấn “Chọn vùng” để khoanh phần cần phân tích. Nếu không khoanh, hệ thống sẽ kiểm tra toàn ảnh. Ảnh và video chỉ được gửi sau khi bạn bắt đầu quét.</p>
    <div class="scanner-tabs"><button data-mode="image" class="${State.mediaMode === 'image' ? 'active' : ''}">Ảnh (${images.length})</button><button data-mode="video" class="${State.mediaMode === 'video' ? 'active' : ''}">Video (${videos.length})</button></div>
    <input class="scanner-filter" id="mediaFilter" type="search" placeholder="Lọc theo tên hoặc URL" value="${escapeHtml(State.mediaFilter)}" ${State.isScanning ? 'disabled' : ''} />
    ${State.mediaMode === 'image' ? `<div class="scanner-toolbar"><strong>${pendingSelectedCount > 0 ? `Chờ quét ${pendingSelectedCount}/10 ảnh` : `Đã chọn ${State.selectedImages.size} ảnh`}</strong><button id="selectAllImages" ${State.isScanning ? 'disabled' : ''}>Chọn nhanh (tối đa 10)</button><button id="clearImages" ${State.isScanning ? 'disabled' : ''}>Bỏ chọn</button></div>` : `<div class="scanner-toolbar"><strong>Đã chọn ${video ? '1 video' : '0/1 video'} · tối đa 120 giây · tối đa 10 khung hình</strong></div>`}
    ${resultPanel}
    <div class="scanner-list">${itemsMarkup || '<p class="scanner-empty">Không tìm thấy ảnh đủ điều kiện trên trang. Ảnh nền CSS, nội dung canvas và ảnh trong iframe có thể không xuất hiện.</p>'}</div>
    ${videoRange}
    <div class="scanner-notice" id="mediaLimitMessage">${escapeHtml(message || State.mediaNotice || (State.mediaMode === 'video' ? (video && !chosenVideoDuration ? 'Chưa đọc được thời lượng hoặc video chưa sẵn sàng. Hãy tải video trên trang rồi thử lại.' : 'Một số video nhúng từ trang ngoài hoặc có bảo vệ bản quyền không thể phân tích trực tiếp.') : ''))}</div>
    <div class="scanner-progress" id="mediaProgress">${State.isScanning ? escapeHtml(State.mediaProgress || 'Đang xử lý') : ''}</div>
    ${State.isScanning ? '<div class="scanner-elapsed" id="mediaElapsed"></div>' : ''}
    <div class="scanner-actions">${State.isScanning ? '<button class="scanner-cancel" id="cancelMediaScan">Hủy quét</button>' : `<button class="scanner-start" id="startMediaScan" ${State.mediaMode === 'image' ? (!State.selectedImages.size ? 'disabled' : '') : (!video || !chosenVideoDuration ? 'disabled' : '')}>${State.mediaMode === 'image' ? (pendingSelectedCount > 0 ? `Quét ${pendingSelectedCount} ảnh đã chọn` : 'Quét ảnh đã chọn') : 'Quét video đã chọn'}</button>${State.mediaMode === 'image' && failedSelectedCount ? `<button class="scanner-retry" id="retryFailedImages">Quét lại ${failedSelectedCount} ảnh lỗi</button>` : ''}${State.mediaMode === 'video' && video && (State.mediaStatuses.get(video.id) || mediaResultStatus(State.mediaResults.get(video.id))) === 'failed' ? '<button class="scanner-retry" id="retryVideoScan">Quét lại video</button>' : ''}`}</div>
  </section>`;
  const applyMediaFilter = () => {
    container.querySelectorAll('.scanner-media-entry').forEach(entry => {
      const card = entry.querySelector('.scanner-media-card');
      entry.hidden = State.mediaFilter ? !card?.dataset.search.includes(State.mediaFilter) : false;
    });
  };
  applyMediaFilter();
  container.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => setMediaMode(button.dataset.mode)));
  document.getElementById('mediaFilter')?.addEventListener('input', event => {
    State.mediaFilter = event.target.value.toLowerCase().trim();
    applyMediaFilter();
  });
  container.querySelectorAll('[data-media-id]').forEach(input => input.addEventListener('change', () => {
    const item = activeItems.find(entry => entry.id === input.dataset.mediaId);
    if (State.mediaMode === 'image') toggleImageSelection(input.dataset.mediaId, input.checked, input);
    else if (item?.type === 'video') {
      State.selectedImages.clear();
      State.selectedVideo = input.checked ? input.dataset.mediaId : null;
      renderMediaScanner();
    }
  }));
  container.querySelectorAll('[data-crop-media-id]').forEach(button => button.addEventListener('click', event => {
    event.preventDefault();
    event.stopPropagation();
    openImageRegionSelector(button.dataset.cropMediaId);
  }));
  document.getElementById('selectAllImages')?.addEventListener('click', () => {
    State.selectedVideo = null;
    const query = State.mediaFilter.toLowerCase().trim();
    const matchingImages = images.filter(item => `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase().includes(query));
    const remainingSlots = Math.max(0, MAX_SCAN_IMAGES - getSelectedPendingImageCount());
    const unselectedPending = matchingImages.filter(item => !State.selectedImages.has(item.id) && isMediaItemPendingScan(item));
    unselectedPending.slice(0, remainingSlots).forEach(item => State.selectedImages.add(item.id));
    const overflow = unselectedPending.length > remainingSlots;
    renderMediaScanner(overflow ? `Đã chọn tối đa ${MAX_SCAN_IMAGES} ảnh chờ quét. Quét xong lượt này bạn có thể chọn thêm các ảnh còn lại.` : '');
  });
  document.getElementById('clearImages')?.addEventListener('click', () => { State.selectedImages.clear(); renderMediaScanner(); });
  document.getElementById('startMediaScan')?.addEventListener('click', () => {
    if (State.mediaMode === 'video') scanSelectedVideo();
    else scanSelectedImages();
  });
  document.getElementById('retryFailedImages')?.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));
  document.getElementById('retryVideoScan')?.addEventListener('click', scanSelectedVideo);
  document.getElementById('cancelMediaScan')?.addEventListener('click', () => State.mediaAbortController?.abort());
  if (State.isScanning) {
    const elapsed = document.getElementById('mediaElapsed');
    if (elapsed && State.mediaStartedAt) elapsed.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }
  if (video) {
    const startInput = document.getElementById('videoStart');
    const endInput = document.getElementById('videoEnd');
    const updateRange = ({ formatInputs = false } = {}) => {
      const start = parseDurationInput(startInput?.value);
      const end = parseDurationInput(endInput?.value);
      const valid = Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end <= chosenVideoDuration && end > start && end - start <= MAX_VIDEO_SECONDS;
      if (formatInputs) {
        if (startInput && Number.isFinite(start) && start >= 0) startInput.value = formatDuration(Math.min(start, chosenVideoDuration), isLongVideo);
        if (endInput && Number.isFinite(end) && end >= 0) endInput.value = formatDuration(Math.min(end, chosenVideoDuration), isLongVideo);
      }
      if (valid) State.mediaSegment = { start, end };
      const summary = document.getElementById('videoRangeSummary');
      if (summary) {
        summary.textContent = Number.isFinite(start) && Number.isFinite(end)
          ? `Đoạn chọn: ${formatDuration(start, isLongVideo)} – ${formatDuration(end, isLongVideo)} (${Math.max(0, Math.round(end - start))} giây)${valid ? '' : ` · Đoạn phải nằm trong video (tối đa ${formatDuration(MAX_VIDEO_SECONDS, isLongVideo)}).`}`
          : `Nhập đúng định dạng ${timeFormatLabel} (ví dụ ${isLongVideo ? '01:05:30' : '01:30'}) hoặc số giây.`;
      }
      const scanButton = document.getElementById('startMediaScan');
      if (scanButton && State.mediaMode === 'video') scanButton.disabled = !valid;
    };
    startInput?.addEventListener('input', () => updateRange());
    endInput?.addEventListener('input', () => updateRange());
    startInput?.addEventListener('blur', () => updateRange({ formatInputs: true }));
    endInput?.addEventListener('blur', () => updateRange({ formatInputs: true }));
    container.querySelectorAll('[data-video-preset]').forEach(presetBtn => {
      presetBtn.addEventListener('click', () => {
        const span = Number(presetBtn.dataset.videoPreset) || 60;
        const targetEnd = Math.min(chosenVideoDuration, span);
        if (startInput) startInput.value = formatDuration(0, isLongVideo);
        if (endInput) endInput.value = formatDuration(targetEnd, isLongVideo);
        updateRange({ formatInputs: true });
      });
    });
    updateRange();
  }
  const newList = container.querySelector('.scanner-list');
  if (newList && prevListScrollTop) newList.scrollTop = prevListScrollTop;
  if (prevContainerScrollTop) container.scrollTop = prevContainerScrollTop;
  if (State.scannerTabMode && prevPageScrollY) window.scrollTo(window.scrollX, prevPageScrollY);
  if (activeMediaId) {
    const focusedInput = [...container.querySelectorAll('[data-media-id]')].find(el => el.dataset.mediaId === activeMediaId);
    focusedInput?.focus({ preventScroll: true });
  }
}

function sameImageRegion(a, b) {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;
}

async function scanSelectedImages({ retryFailedOnly = false } = {}) {
  if (State.isScanning || State.mediaMode !== 'image' || !State.selectedImages.size) return;
  const queue = State.mediaItems.filter(item => {
    if (!State.selectedImages.has(item.id)) return false;
    const existingResult = State.mediaResults.get(item.id);
    const currentStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(existingResult);
    if (retryFailedOnly) return currentStatus === 'failed';
    return isMediaItemPendingScan(item);
  });
  if (queue.length > MAX_SCAN_IMAGES) {
    renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh mới trong một lần quét. Vui lòng bỏ chọn bớt trước khi quét.');
    return;
  }
  if (!queue.length) {
    renderMediaScanner(retryFailedOnly
      ? 'Không có ảnh lỗi trong lựa chọn để quét lại.'
      : 'Tất cả ảnh đã chọn đều đã có kết quả. Hãy chọn thêm ảnh mới hoặc khoanh lại vùng để quét tiếp.');
    return;
  }
  if (!State.scannerTabMode) {
    try {
      await openPersistentMediaScanner('image', queue.map(item => item.id));
    } catch (error) {
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);
    }
    return;
  }
  const hasCroppedImages = queue.some(item => State.imageRegions.has(item.id));
  const mediaDescription = hasCroppedImages
    ? 'các ảnh bạn chọn; với ảnh đã khoanh, chỉ phần trong khung'
    : 'các ảnh bạn chọn';
  if (!confirmRemoteMediaSubmission(mediaDescription)) {
    renderMediaScanner('Đã hủy gửi ảnh tới API từ xa.');
    return;
  }
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = queue.map(item => item.id);
  State.mediaStageDetail = '';
  State.mediaActiveId = null;
  State.mediaProgress = 'Đang kết nối máy chủ phân tích…';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('image', State.mediaAbortController.signal);
    queue.forEach(item => {
      State.mediaStatuses.set(item.id, 'queued');
      State.mediaResults.delete(item.id);
    });
    startMediaElapsedTimer();
    updateImageQueueProgress();
    await persistMediaResults();
    renderMediaScanner();
    for (const item of queue) {
      if (State.mediaAbortController.signal.aborted) break;
      State.mediaActiveId = item.id;
      State.mediaStatuses.set(item.id, 'preparing');
      updateImageQueueProgress();
      renderMediaScanner();
      let completedItem = false;
      for (let attempt = 0; attempt < 2 && !completedItem; attempt += 1) {
        try {
          State.mediaStatuses.set(item.id, 'analyzing');
          State.mediaStageDetail = `đang gửi ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length}${attempt ? ' · thử lại lần cuối' : ''}`;
          updateImageQueueProgress();
          renderMediaScanner();
          const selectedRegion = State.imageRegions.get(item.id);
          const mediaToAnalyze = await createCroppedMediaItemForScan(item);
          const response = await ApiService.analyzeDeepfake(State.currentUrl, [mediaToAnalyze], State.mediaAbortController.signal, State.mediaSessionId);
          const result = response.items?.find(entry => entry.id === item.id) || { id: item.id, src: item.src, type: item.type, error: 'Backend không trả kết quả cho media này.' };
          result.src = item.src;
          if (selectedRegion) result.selected_region = selectedRegion;
          result.processing_time_ms = response.processing_time_ms ?? result.processing_time_ms;
          State.mediaResults.set(item.id, result);
          State.mediaStatuses.set(item.id, mediaResultStatus(result));
          completedItem = true;
          await persistMediaResults();
        } catch (error) {
          if (error.name === 'AbortError') {
            State.mediaStatuses.set(item.id, 'cancelled');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
            await persistMediaResults();
            completedItem = true;
          } else if (attempt === 0 && isRetryableScanError(error)) {
            State.mediaStageDetail = `lỗi tạm thời ở ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length} · sẽ thử lại 1 lần`;
            updateImageQueueProgress();
            renderMediaScanner();
            continue;
          } else {
            State.mediaStatuses.set(item.id, 'failed');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.message });
            await persistMediaResults();
            completedItem = true;
          }
        }
      }
      State.mediaActiveId = null;
      State.mediaStageDetail = '';
      updateImageQueueProgress();
      renderMediaScanner();
      if (State.mediaAbortController.signal.aborted) break;
    }
    if (State.mediaAbortController.signal.aborted) {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, 'cancelled');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
        }
      }
      updateImageQueueProgress();
      await persistMediaResults();
    }
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên quét: ${error.message}`;
    } else {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.name === 'AbortError' ? 'Đã hủy' : error.message });
        }
      }
      await persistMediaResults();
    }
  } finally {
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaAbortController = null;
    State.mediaStageDetail = '';
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

function waitForScanOperation(operation, signal, timeoutMs, timeoutMessage) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (error) reject(error);
      else resolve(value);
    };
    const timer = setTimeout(() => finish(new Error(timeoutMessage)), timeoutMs);
    if (signal?.aborted) {
      finish(new DOMException('Đã hủy thao tác.', 'AbortError'));
      return;
    }
    signal?.addEventListener('abort', () => finish(new DOMException('Đã hủy thao tác.', 'AbortError')), { once: true });
    Promise.resolve().then(operation).then(value => finish(null, value)).catch(error => finish(error));
  });
}

async function captureVideoFrameFromPage(tab, video, timestamp, segmentStart, segmentEnd) {
  const frame = await sendPageMessage(tab.id, {
    action: 'captureVideoFrameForAnalysis', id: video.id, timestamp, segmentStart, segmentEnd,
  }, tab.url);
  if (!frame?.ok || !frame.data_url) {
    throw new Error(frame?.error || 'Không thể đọc frame trực tiếp từ video.');
  }
  const bitmap = await createImageBitmap(await (await fetch(frame.data_url)).blob());
  try {
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Không tạo được bộ đệm lọc frame.');
    context.drawImage(bitmap, 0, 0);
    const filter = await YuNetClientFilter.hasFace(context.getImageData(0, 0, canvas.width, canvas.height));
    if (!filter.found) {
      return { timestamp_seconds: frame.timestampSeconds, client_face_found: false, client_filter_ms: filter.elapsedMs };
    }
    return {
      data_url: frame.data_url,
      timestamp_seconds: frame.timestampSeconds,
      client_face_found: true,
      client_filter_ms: filter.elapsedMs,
    };
  } finally {
    bitmap.close();
  }
}

async function scanSelectedVideo() {
  const video = State.mediaItems.find(item => item.id === State.selectedVideo && item.type === 'video');
  if (State.isScanning || !video || !Number.isFinite(video.duration) || video.duration <= 0) return;
  const start = parseDurationInput(document.getElementById('videoStart')?.value);
  const end = parseDurationInput(document.getElementById('videoEnd')?.value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > video.duration || end - start > MAX_VIDEO_SECONDS) {
    renderMediaScanner('Đoạn video phải đúng định dạng MM:SS, nằm trong thời lượng video và không vượt quá 02:00.');
    return;
  }
  if (!State.scannerTabMode) {
    try {
      await openPersistentMediaScanner('video', [video.id], { start, end });
    } catch (error) {
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);
    }
    return;
  }
  const tab = State.currentTabId && chrome.tabs?.get
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab();
  if (!tab.id || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {
    renderMediaScanner('Trình duyệt không cho phép chụp frame từ tab hiện tại.');
    return;
  }
  if (!confirmRemoteMediaSubmission('các frame khuôn mặt được giữ lại')) {
    renderMediaScanner('Đã hủy gửi frame tới API từ xa.');
    return;
  }
  const frameCount = 10;
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = [video.id];
  State.mediaSegment = { start, end };
  startMediaElapsedTimer();
  State.mediaProgress = 'Đang kết nối máy chủ phân tích…';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('video', State.mediaAbortController.signal);
    State.mediaStatuses.set(video.id, 'preparing');
    State.mediaResults.delete(video.id);
    await persistMediaResults();
    State.mediaProgress = `Đang chuẩn bị video · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const frames = [];
    const filterTimes = [];
    let rejectedFrames = 0;
    for (let index = 0; index < frameCount; index += 1) {
      if (State.mediaAbortController.signal.aborted) break;
      const timestamp = start + (end - start) * ((index + 0.5) / frameCount);
      State.mediaStatuses.set(video.id, 'extracting');
      State.mediaProgress = 'Đang đọc frame ' + (index + 1) + '/' + frameCount + ' trực tiếp từ video · có mặt ' + frames.length + ' · bỏ qua ' + rejectedFrames + ' · đoạn ' + formatDuration(start) + '–' + formatDuration(end);
      renderMediaScanner();
      const frame = await waitForScanOperation(
        () => captureVideoFrameFromPage(tab, video, timestamp, start, end),
        State.mediaAbortController.signal,
        25000,
        'Frame ' + (index + 1) + '/10 không phản hồi sau 25 giây. Video có thể bị CORS/DRM chặn hoặc không còn sẵn sàng.',
      );
      if (Number.isFinite(frame.client_filter_ms)) filterTimes.push(frame.client_filter_ms);
      if (frame.client_face_found && frame.data_url) {
        const lastTs = frames.length ? frames[frames.length - 1].timestamp_seconds : -Infinity;
        let resolvedTs = Number(frame.timestamp_seconds);
        if (!Number.isFinite(resolvedTs) || resolvedTs < start || resolvedTs > end || resolvedTs <= lastTs) {
          resolvedTs = (timestamp > lastTs && timestamp <= end) ? timestamp : Math.min(end, Math.max(start, lastTs + 0.001));
        }
        if (resolvedTs > lastTs && resolvedTs >= start && resolvedTs <= end) {
          frames.push({ data_url: frame.data_url, timestamp_seconds: Number(resolvedTs.toFixed(4)) });
        }
      } else {
        rejectedFrames += 1;
      }
      await new Promise(resolve => setTimeout(resolve, 150));
    }
    if (State.mediaAbortController.signal.aborted) {
      State.mediaStatuses.set(video.id, 'cancelled');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: 'Đã hủy quét.' });
      await persistMediaResults();
      return;
    }
    const sortedFilterTimes = [...filterTimes].sort((a, b) => a - b);
    const clientFilterStats = {
      model: 'YuNet 2026may · ONNX Runtime Web WASM',
      runtime_initialization_ms: YuNetClientFilter.initializationMs === null
        ? null : Number(YuNetClientFilter.initializationMs.toFixed(2)),
      sampled_frames: filterTimes.length,
      candidate_frames: frames.length,
      rejected_frames: rejectedFrames,
      mean_ms_per_frame: filterTimes.length ? Number((filterTimes.reduce((sum, value) => sum + value, 0) / filterTimes.length).toFixed(2)) : null,
      p95_ms_per_frame: sortedFilterTimes.length ? Number(sortedFilterTimes[Math.min(sortedFilterTimes.length - 1, Math.ceil(sortedFilterTimes.length * 0.95) - 1)].toFixed(2)) : null,
    };
    if (frames.length < 3) {
      State.mediaStatuses.set(video.id, 'inconclusive');
      State.mediaResults.set(video.id, {
        id: video.id, src: video.src, type: 'video', status: 'NO_DATA',
        error: `Chỉ tìm thấy ${frames.length}/10 khung hình có khuôn mặt; cần ít nhất 3 khung hình để phân tích.`,
        client_filter_stats: clientFilterStats, face_detected: false
      });
      State.mediaNotice = `Chưa đủ 3 khung hình có khuôn mặt để gửi phân tích (đã bỏ qua ${rejectedFrames} khung hình không có mặt).`;
      await persistMediaResults();
      showToast(`Chỉ tìm thấy ${frames.length}/10 khung hình có khuôn mặt`, 'warning');
      return;
    }
    State.mediaStatuses.set(video.id, 'uploading');
    State.mediaProgress = `Đã giữ ${frames.length}/${frameCount} khung hình có khuôn mặt · đang gửi phân tích · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const payload = {
      id: video.id,
      src: video.src,
      session_id: State.mediaSessionId,
      duration_seconds: video.duration,
      segment_start_seconds: start,
      segment_end_seconds: end,
      frames,
      client_filter_stats: clientFilterStats,
    };
    let response;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        response = await ApiService.analyzeVideo(State.currentUrl, payload, State.mediaAbortController.signal);
        break;
      } catch (error) {
        if (attempt === 0 && isRetryableScanError(error)) {
          State.mediaProgress = 'Lỗi mạng tạm thời · đang thử gửi lại 1 lần';
          renderMediaScanner();
          continue;
        }
        throw error;
      }
    }
    State.mediaResults.set(video.id, response.items?.[0] || { id: video.id, src: video.src, type: 'video', error: 'Backend không trả kết quả video.' });
    State.mediaStatuses.set(video.id, mediaResultStatus(State.mediaResults.get(video.id)));
    await persistMediaResults();
    showToast('Đã hoàn tất phân tích video', 'success');
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên video: ${error.message}`;
    } else {
      State.mediaStatuses.set(video.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: error.name === 'AbortError' ? 'Đã hủy quét.' : error.message });
      await persistMediaResults();
    }
    if (error.name !== 'AbortError') showToast(error.message || 'Quét video thất bại', 'error');
  } finally {
    try {
      await waitForScanOperation(
        () => sendPageMessage(tab.id, { action: 'restoreVideoAfterCapture', id: video.id }, tab.url),
        null, 5000, 'Không thể khôi phục trạng thái video đúng hạn.',
      );
    } catch { }
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaProgress = '';
    State.mediaAbortController = null;
    State.mediaSegment = null;
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

async function restoreMediaScanHandoff(handoffId) {
  const handoff = await consumeMediaScanHandoff(handoffId);
  if (!handoff || !Number.isInteger(handoff.tabId) || !/^https?:\/\//i.test(handoff.url || '')) {
    throw new Error('Phiên chuyển sang màn hình quét đã hết hạn. Hãy chọn media và bắt đầu lại.');
  }
  const sourceTab = await chrome.tabs.get(handoff.tabId);
  if (!sourceTab?.url || sourceTab.url !== handoff.url) {
    throw new Error('Trang nguồn đã thay đổi. Hãy mở lại media scanner trên trang cần quét.');
  }
  State.scannerTabMode = true;
  const scannerTab = await getCurrentExtensionTab();
  State.scannerTabId = scannerTab?.id || null;
  State.currentTabId = sourceTab.id;
  State.currentUrl = sourceTab.url;
  State.mediaMode = handoff.mode === 'video' ? 'video' : 'image';
  State.mediaSegment = handoff.segment || null;
  State.mediaItems = await discoverMedia(sourceTab);
  const currentIds = new Set(State.mediaItems.map(item => item.id));
  if (State.mediaMode === 'image') {
    State.selectedImages = new Set((handoff.selectedIds || []).filter(id => currentIds.has(id)));
    State.imageRegions = new Map(Object.entries(handoff.imageRegions || {})
      .filter(([id, region]) => currentIds.has(id) && isNormalizedImageRegion(region)));
  } else {
    State.selectedVideo = currentIds.has(handoff.selectedIds?.[0]) ? handoff.selectedIds[0] : null;
  }
  const cacheKey = `media_scan_v2_${State.currentTabId}`;
  const cached = await safeStorageGet(cacheKey);
  const scan = cached[cacheKey];
  State.mediaResults = new Map(scan?.url === State.currentUrl
    ? Object.entries(scan.results || {}).filter(([id, result]) => currentIds.has(id)
      && State.mediaItems.some(item => item.id === id && item.src === result.src)) : []);
  State.mediaStatuses = new Map([...State.mediaResults].map(([id, result]) => [id, mediaResultStatus(result)]));
  UI.setPageInfo(sourceTab);
  UI.showView('deepfakeDetailView');
  const missing = handoff.selectedIds?.length - (State.mediaMode === 'image' ? State.selectedImages.size : Number(Boolean(State.selectedVideo)));
  renderMediaScanner(missing > 0 ? `${missing} mục đã chọn không còn trên trang nguồn; các mục còn lại sẽ tiếp tục.` : '');
  return (State.mediaMode === 'image' ? State.selectedImages.size > 0 : Boolean(State.selectedVideo));
}

function renderModelPredictions(predictions) {
  if (!Array.isArray(predictions) || predictions.length === 0) return '';
  const rows = predictions.map((model, idx) => {
    const score = model.status === 'COMPLETED' && Number.isFinite(Number(model.score))
      ? `${Number(model.score).toFixed(1)}/100 · ${escapeHtml(getClassificationLabel(model.classification))}`
      : escapeHtml(getPipelineStatusLabel(model.status || 'NO_DATA'));
    const error = model.error ? `<div class="signal-desc">${escapeHtml(localizeUiText(model.error))}</div>` : '';
    return `<div class="signal-desc"><strong>Bộ phân tích ${idx + 1}:</strong> ${score}</div>${error}`;
  }).join('');
  const note = predictions.length > 1
    ? 'Điểm tổng hợp từ nhiều bộ đánh giá để tăng độ tin cậy.'
    : 'Điểm đánh giá trên thang 0–100.';
  return `<div class="model-predictions"><div class="signal-desc"><strong>Chi tiết các bộ phân tích</strong></div>${rows}<div class="signal-desc">${note}</div></div>`;
}

function renderDeepfakeDetail(result) {
  const container = document.getElementById('deepfakeDetailContent');
  if (!result || !Array.isArray(result.items) || result.items.length === 0) {
    const message = localizeUiText(result?.error) || 'Chọn ảnh hoặc video trên trang để bắt đầu kiểm tra.';
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">${escapeHtml(getPipelineStatusLabel(result?.status || 'NO_DATA'))}</div><div class="empty-detail-desc">${escapeHtml(message)}</div><button class="empty-detail-btn" id="emptyScanDfBtn">Chọn ảnh/video</button></div>`;
    const btn = document.getElementById('emptyScanDfBtn');
    if (btn) btn.addEventListener('click', () => setDeepfakeDetailTab('scanner'));
    return;
  }

  const scoreFor = (status, scoreType, value) => status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType)
    && Number.isFinite(value) ? value : null;
  const overallScore = scoreFor(result.status, result.score_type, result.overall_score);
  const explanation = result.explanation || {};
  const explanationByScope = new Map();
  for (const entry of (explanation.items || [])) {
    if (!entry?.scope) continue;
    if (!explanationByScope.has(entry.scope)) explanationByScope.set(entry.scope, []);
    explanationByScope.get(entry.scope).push(entry);
  }

  const mediaItems = result.items.map(rawItem => {
    const item = resolveMediaItem(rawItem);
    const score = scoreFor(item.status, item.score_type, item.deepfake_score);
    const meterStyle = '';
    const meterClass = score !== null ? `confidence-meter-fill ${getBarClass(score)}` : 'confidence-meter-fill';
    const thumbSrc = item.thumbnail && !String(item.thumbnail).startsWith('img_') ? item.thumbnail : '';
    const icon = thumbSrc
      ? `<img src="${escapeHtml(thumbSrc)}" alt="" />`
      : item.type === 'video'
        ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>`
        : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`;
    const mediaName = getMediaDisplayName(item);
    const frames = renderVideoFrameFindings(item.frame_findings, mediaName);
    const scopedEntries = explanationByScope.get(item.id) || item.explanation?.items || [];
    const inlineReason = (Array.isArray(item.frame_findings) && item.frame_findings.length)
      ? ''
      : summarizeFaceExplanation(item, score, scopedEntries);
    const reasonHtml = inlineReason ? `<div class="signal-desc">${escapeHtml(inlineReason)}</div>` : '';
    const filterStats = item.client_filter_stats;
    const filterStatsView = filterStats ? `<details class="tech-details"><summary>Thông số lọc khuôn mặt trên trình duyệt</summary><div class="signal-desc">Thời gian lọc trung bình: ${filterStats.mean_ms_per_frame != null && Number.isFinite(Number(filterStats.mean_ms_per_frame)) ? `${Number(filterStats.mean_ms_per_frame).toFixed(2)} ms/khung hình` : 'chưa đo'}. Chỉ tính thời gian lọc cục bộ trên máy bạn.</div></details>` : '';
    const heatmap = (item.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));
    const faceBox = Array.isArray(item.face_bbox) && item.face_bbox.length === 4
      ? `<div class="signal-desc">Vùng mặt được kiểm tra (tọa độ): ${item.face_bbox.map(Number).join(', ')}</div>` : '';
    const scoreLabel = score === null ? getPipelineStatusLabel(item.status) : escapeHtml(getClassificationLabel(item.classification));
    const zoomCaption = score === null ? `${mediaName} · ${scoreLabel}` : `${mediaName} · ${score.toFixed(1)}/100 · ${scoreLabel}`;
    const heatmapView = (heatmap && !(Array.isArray(item.frame_findings) && item.frame_findings.length))
      ? `<div class="signal-desc">Vùng ảnh đáng chú ý (bấm để phóng to):</div><img class="gradcam-zoomable" src="${escapeHtml(heatmap)}" data-zoom-caption="${escapeHtml(zoomCaption)}" alt="Vùng ảnh đáng chú ý" style="display:block;max-width:220px;border-radius:8px;margin:6px 0 10px" />` : '';
    const modelPreds = renderModelPredictions(item.model_predictions);
    const techBlock = (filterStatsView || faceBox || modelPreds)
      ? `<details class="tech-details"><summary>Chi tiết vùng mặt & đánh giá thành phần</summary>${faceBox}${modelPreds}${filterStatsView ? filterStatsView.replace(/<\/?details[^>]*>|<summary>.*?<\/summary>/g, '') : ''}</details>`
      : '';
    return `<div class="media-item"><div class="media-thumb">${icon}</div><div class="media-info"><div class="media-name" title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</div><div class="media-type">${escapeHtml(item.type === 'video' ? 'VIDEO' : 'ẢNH')} · ${scoreLabel}${score === null || item.confidence == null ? '' : ` · độ tin cậy ${Number(item.confidence).toFixed(0)}%`}</div>${score === null ? '' : `<div class="confidence-meter"><div class="${meterClass}" style="width:${score}%;${meterStyle}"></div></div>`}${item.error ? `<div class="signal-desc">${escapeHtml(localizeUiText(item.error))}</div>` : ''}${reasonHtml}${heatmapView}${frames}${techBlock}</div><div class="media-score ${score === null ? '' : `score-${getRiskLevel(score)}`}">${score === null ? escapeHtml(getPipelineStatusLabel(item.status)) : score.toFixed(1)}</div></div>`;
  }).join('');
  const hasMultiModelOutput = result.items.some(item => Array.isArray(item.model_predictions) && item.model_predictions.length > 1);
  const overallCls = overallScore !== null ? `score-${getRiskLevel(overallScore)}` : '';
  const summary = overallScore === null
    ? `<div class="empty-detail-desc">${escapeHtml(localizeUiText(result.error) || 'Lượt quét này chưa có điểm đánh giá tổng hợp.')}</div>`
    : `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ${overallCls}">${overallScore.toFixed(1)}</div><div class="score-dist-label">${hasMultiModelOutput ? 'Điểm rủi ro tổng hợp / 100' : 'Mức rủi ro cao nhất / 100'}</div></div><div class="score-dist-item"><div class="score-dist-val">${result.flagged_count ?? '—'}/${result.media_count}</div><div class="score-dist-label">Mục đáng ngờ / đã kiểm tra</div></div></div>`;

  const unscopedExplanations = (explanation.items || []).filter(entry => !entry?.scope).map(entry => `
    <div class="signal-item"><div class="signal-info">
      <div class="xai-factor-header"><span class="signal-name">${escapeHtml(localizeUiText(entry.name))}</span>${formatXaiBadge(entry)}</div>
      ${(entry.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(localizeUiText(value))}</div>`).join('')}
    </div></div>`).join('');
  const limitationsHtml = (explanation.limitations || []).length
    ? `<div class="detail-section"><details class="tech-details"><summary>Lưu ý khi đọc kết quả</summary>${(explanation.limitations || []).map(value => `<div class="signal-desc">${escapeHtml(localizeUiText(value))}</div>`).join('')}</details></div>`
    : '';
  const extraExplainSection = unscopedExplanations
    ? `<div class="detail-section"><div class="detail-section-title">Giải thích chung</div>${unscopedExplanations}</div>`
    : '';

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Tổng quan ảnh & video${result.status && result.status !== 'COMPLETED' ? ` · ${escapeHtml(getPipelineStatusLabel(result.status))}` : ''}</div>
      ${summary}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Nội dung đã kiểm tra (${result.media_count ?? result.items.length})</div>
      ${mediaItems}
    </div>
    ${extraExplainSection}
    ${limitationsHtml}`;
}

// PHISHING DETAIL VIEW
// ============================================================
function renderPhishingDetail(result) {
  const container = document.getElementById('phishingDetailContent');
  if (!result) {
    let previewUrl = 'Chưa có địa chỉ trang hợp lệ';
    let isSupportedHttp = false;
    try {
      const parsed = new URL(State.currentUrl);
      isSupportedHttp = /^https?:$/i.test(parsed.protocol);
      previewUrl = `${parsed.hostname}${parsed.pathname && parsed.pathname !== '/' ? parsed.pathname : ''}`;
    } catch {
      previewUrl = 'Trang đặc biệt của trình duyệt hoặc nội bộ';
    }
    container.innerHTML = `<div class="detail-section">
      <div class="phishing-domain-main">${escapeHtml(previewUrl)}</div>
      <div class="empty-detail-desc" style="margin-top:6px">${isSupportedHttp
        ? 'Trang web chưa được kiểm tra. Hệ thống sẽ phân tích địa chỉ trang, tên miền, biểu mẫu và nội dung hiển thị để tìm dấu hiệu lừa đảo.'
        : 'Trang hiện tại không thuộc HTTP/HTTPS nên không thể quét dấu hiệu lừa đảo.'}</div>
      <div class="phishing-advice-box" style="margin-top:10px">Lưu ý: Kết quả dựa trên địa chỉ và nội dung trang tại thời điểm quét, chỉ mang tính hỗ trợ đánh giá.</div>
      ${isSupportedHttp ? '<button type="button" class="empty-detail-btn" id="emptyScanPhishingBtn" style="margin-top:12px;width:100%">Kiểm tra trang web</button>' : ''}
    </div>`;
    document.getElementById('emptyScanPhishingBtn')?.addEventListener('click', (event) => {
      const btn = event.currentTarget;
      btn.disabled = true;
      btn.textContent = 'Đang kiểm tra…';
      runPhishingOnly();
    });
    return;
  }

  const status = result.status || 'MODEL_NOT_CONFIGURED';
  const modelScore = status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
    && Number.isFinite(result.overall_score) ? result.overall_score : null;
  const heuristic = result.heuristic_analysis;
  const url = result.url_analysis || {};
  const content = result.content_analysis || {};
  const behavior = result.behavior_analysis || {};
  const esc = value => escapeHtml(String(value ?? ''));
  const levelLabels = {
    LOW: 'Ít dấu hiệu bất thường',
    MEDIUM: 'Có vài dấu hiệu cần chú ý',
    HIGH: 'Nhiều dấu hiệu đáng ngờ',
    CRITICAL: 'Rất nhiều dấu hiệu nguy hiểm',
  };
  const feedStatusLabels = {
    READY: 'Đang hoạt động', NOT_CONFIGURED: 'Chưa có dữ liệu',
    STALE: 'Đã cũ, tạm ngừng đối chiếu', INVALID: 'Không hợp lệ, tạm ngừng đối chiếu',
  };
  const checklistFeedLabels = {
    READY: 'Không trùng cảnh báo', NOT_CONFIGURED: 'Chưa đối chiếu',
    STALE: 'Chưa đối chiếu', INVALID: 'Chưa đối chiếu',
  };
  const brandMatchLabels = {
    EXACT: 'Trùng khớp thương hiệu',
    LOOKALIKE: 'Gần giống thương hiệu (nghi giả mạo)',
    TYPOSQUATTING: 'Tên miền gần giống giả mạo',
    SUBDOMAIN: 'Chèn tên thương hiệu vào tên miền phụ',
    NONE: 'Không phát hiện',
  };
  const scoreColorCls = modelScore !== null ? `score-${getRiskLevel(modelScore)}` : '';
  const effectiveLevel = modelScore !== null
    ? getRiskLevel(modelScore)
    : (heuristic?.risk_level === 'CRITICAL' || heuristic?.public_url_feed_match ? 'danger'
      : heuristic?.risk_level === 'HIGH' ? 'warning' : 'safe');
  const urlDisplay = url.scanned_url || (url.domain ? `${url.has_https ? 'https' : 'http'}://${url.domain}/` : 'Không có địa chỉ');
  const mainDomain = url.registered_domain || url.domain || 'Trang web hiện tại';
  const brandMatchKey = String(url.brand_match?.match_type || '').toUpperCase();
  const brandMatchText = brandMatchLabels[brandMatchKey] || url.brand_match?.match_type || 'Không phát hiện';
  const isBrandSuspicious = Boolean(brandMatchKey && !['NONE', 'EXACT'].includes(brandMatchKey));
  const feedHit = heuristic?.public_url_feed_match === true;
  const passwordCount = Number(content.password_form_count || 0);
  const externalFormCount = Number(behavior.external_form_count || 0);
  const headlineAdvice = status !== 'COMPLETED'
    ? ''
    : (feedHit || isBrandSuspicious)
      ? 'Cảnh báo nghiêm trọng: có dấu hiệu giả mạo hoặc trùng danh sách lừa đảo. Hãy đóng trang và tự truy cập địa chỉ chính thức.'
      : effectiveLevel === 'danger'
        ? 'Không nên nhập mật khẩu, mã OTP hay thông tin thanh toán trên trang này.'
        : effectiveLevel === 'warning'
          ? (url.has_https === false
            ? 'Trang chưa có HTTPS (mã hóa kết nối). Không nên gửi mật khẩu hay thông tin cá nhân.'
            : (passwordCount > 0 || externalFormCount > 0)
              ? 'Kiểm tra kỹ tên miền chính thức trước khi đăng nhập hoặc gửi thông tin biểu mẫu.'
              : 'Có một vài dấu hiệu bất thường. Hãy xác minh nguồn gốc trang web trước khi thao tác.')
          : 'Chưa phát hiện dấu hiệu lừa đảo rõ rệt. Luôn kiểm tra đúng tên miền trước khi đăng nhập.';

  const heroSummary = status === 'COMPLETED' && modelScore !== null
    ? `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ${scoreColorCls}">${modelScore.toFixed(1)}</div><div class="score-dist-label">Điểm rủi ro / 100</div></div><div class="score-dist-item"><div class="score-dist-val ${scoreColorCls}">${esc(getRiskLabel(modelScore))}</div><div class="score-dist-label">Nhận định</div></div></div>`
    : status === 'MOCK'
      ? `<div class="empty-detail-desc">Đây là dữ liệu giả lập chỉ phục vụ kiểm thử, không phải kết quả phân tích thật.</div>`
      : status === 'MODEL_ERROR'
        ? `<div class="empty-detail-desc">${esc(localizeUiText(result.error) || 'Không thể nhận kết quả từ bộ phân tích.')}</div>`
        : `<div class="empty-detail-desc">${esc(getPipelineStatusLabel(status))}: chưa có kết luận cuối cùng từ bộ đánh giá.</div>`;
  const indicatorRows = (result.rule_indicators || []).map(item => `
    <div class="signal-item">
      <div class="signal-icon ${item.severity === 'high' || item.severity === 'critical' ? 'signal-high' : 'signal-low'}">!</div>
      <div class="signal-info">
        <div class="signal-name">${esc(localizeUiText(item.title))}</div>
        <div class="signal-desc">${esc(localizeUiText(item.description))}</div>
        ${(item.evidence || []).map(e => `<div class="signal-desc">• ${esc(localizeUiText(e))}</div>`).join('')}
      </div>
    </div>`).join('');
  const extraRecommendations = '';
  const keywordLabels = { login: 'Ngôn từ đăng nhập', account_verification: 'Xác minh tài khoản', otp: 'Mã OTP / xác thực', banking_payment: 'Ngân hàng / thanh toán', urgency_threat: 'Khẩn cấp / đe dọa', prize_reward: 'Giải thưởng / quà tặng' };
  const matchedKeywords = [];
  for (const [key, item] of Object.entries(content.keyword_categories || {})) {
    const matches = Array.isArray(item?.matches) ? item.matches : [];
    const label = keywordLabels[key] || key;
    if (matches.length) matchedKeywords.push(`<div class="signal-desc"><strong>${esc(label)}:</strong> ${matches.map(esc).join(', ')}</div>`);
  }
  const hasKeywordIndicator = (result.rule_indicators || []).some(item => /sensitive request wording|yêu cầu thông tin nhạy cảm/i.test(String(item?.title || '')));
  const alertsInsideChecklist = [
    indicatorRows ? `<div style="margin-top:10px">${indicatorRows}${extraRecommendations ? `<ul style="margin:6px 0 0 16px;font-size:12px;line-height:1.5">${extraRecommendations}</ul>` : ''}</div>` : '',
    (!hasKeywordIndicator && matchedKeywords.length) ? `<div style="margin-top:8px"><div class="signal-desc"><strong>Từ khóa nhạy cảm phát hiện trên trang:</strong></div>${matchedKeywords.join('')}</div>` : '',
  ].filter(Boolean).join('');

  const urlRows = [
    ['Độ dài địa chỉ', `${Number(url.url_length || 0)} ký tự`], ['Độ dài tên miền', `${Number(url.domain_length || 0)} ký tự`],
    ['Tên miền phụ', `${Number(url.subdomain_count || 0)}${url.subdomains ? ` · ${esc(url.subdomains)}` : ''}`],
    ['Đường dẫn', `${Number(url.path_length || 0)} ký tự · ${Number(url.path_depth || 0)} cấp`],
    ['Tham số kèm theo', Number(url.query_parameter_count || 0)], ['Dấu chấm / gạch nối', `${Number(url.dot_count || 0)} / ${Number(url.hyphen_count || 0)}`],
    ['Tỷ lệ chữ số', `${(Number(url.digit_ratio || 0) * 100).toFixed(1)}%`], ['Tên miền dùng địa chỉ IP', url.is_ip_address ? 'Có' : 'Không'],
    ['Dịch vụ rút gọn đường dẫn', url.is_shortener ? 'Có' : 'Không'],
    ['Ký tự lạ giả mạo tên miền', url.has_unicode_or_punycode ? 'Có dấu hiệu' : 'Không phát hiện'],
  ].map(([label, value]) => `<div class="signal-desc"><strong>${esc(label)}:</strong> ${value}</div>`).join('');

  const modelExplanation = result.model_explanation || {};
  const allEvidenceItems = dedupeXaiItems(modelExplanation.items || []);
  const sortedEvidenceItems = [...allEvidenceItems].sort((a, b) => Math.abs(Number(b?.contribution) || 0) - Math.abs(Number(a?.contribution) || 0));
  const maxAbsPh = sortedEvidenceItems.reduce((m, it) => Math.max(m, Math.abs(Number(it?.contribution) || 0)), 0);
  const renderEvidenceItem = item => `<div class="xai-factor"><div class="xai-factor-header"><span class="xai-factor-name">${esc(localizeUiText(item.name))}</span>${formatXaiBadge(item, '', maxAbsPh)}</div>${getFriendlyXaiEvidence(item).slice(0, 1).map(evidence => `<div class="signal-desc">${esc(evidence)}</div>`).join('')}</div>`;
  const primaryEvidence = sortedEvidenceItems.slice(0, 3).map(renderEvidenceItem).join('');
  const extraEvidenceItems = sortedEvidenceItems.slice(3).map(renderEvidenceItem).join('');
  const defaultSafeMsg = effectiveLevel === 'safe'
    ? 'Trang web chưa có dấu hiệu bất thường nào đáng chú ý.'
    : (localizeUiText(modelExplanation.message) || 'Chưa có thông tin giải thích chi tiết cho kết quả này.');

  const redirectState = behavior.redirect_count == null ? 'Chưa ghi nhận' : `${Number(behavior.redirect_count)} lần`;
  const verificationNotice = isVerificationInterstitial(State.currentTitle)
    ? '<div class="scanner-notice">Trang hiện chỉ hiển thị bước xác minh hoặc bảo vệ. Kết quả có thể không phản ánh nội dung của trang gốc.</div>'
    : '';
  const modelPredsHtml = Array.isArray(result.model_predictions) && result.model_predictions.length
    ? renderModelPredictions(result.model_predictions)
    : '';
  const feedDetailHtml = heuristic
    ? `<div class="signal-desc">Đối chiếu danh sách lừa đảo: <strong>${esc(feedStatusLabels[heuristic.public_url_feed_status] || heuristic.public_url_feed_status || 'chưa xác định')}</strong>${heuristic.public_url_feed_entries ? ` (${Number(heuristic.public_url_feed_entries).toLocaleString('vi-VN')} địa chỉ)` : ''}.</div>`
    : '';
  const limitationsHtml = (modelExplanation.limitations || []).length
    ? (modelExplanation.limitations || []).map(value => `<div class="signal-desc">${esc(localizeUiText(value))}</div>`).join('')
    : '';

  const reasonListHtml = primaryEvidence
    ? `<div style="margin-top:10px"><div class="signal-desc" style="margin-bottom:4px"><strong>Lý do đánh giá:</strong></div><div class="xai-factors">${primaryEvidence}</div>${extraEvidenceItems ? `<details class="tech-details" style="margin-top:6px"><summary>Xem thêm ${sortedEvidenceItems.length - 3} dấu hiệu khác</summary><div class="xai-factors" style="margin-top:6px">${extraEvidenceItems}</div></details>` : ''}<div class="xai-more-hint" style="margin-top:6px">Lưu ý: Mỗi dấu hiệu riêng lẻ cũng có thể xuất hiện trên website hợp lệ; kết quả dựa trên tổng hợp nhiều yếu tố.</div></div>`
    : (!alertsInsideChecklist ? `<div class="empty-detail-desc" style="margin-top:10px">${esc(defaultSafeMsg)}</div>` : '');

  const techDetailsHtml = `
      <details class="tech-details" style="margin-top:10px">
        <summary>Thông tin kỹ thuật trang web</summary>
        ${modelPredsHtml}
        ${heuristic?.public_url_feed_entries ? `<div class="signal-desc"><strong>Cơ sở dữ liệu đối chiếu:</strong> ${Number(heuristic.public_url_feed_entries).toLocaleString('vi-VN')} địa chỉ lừa đảo.</div>` : ''}
        <div class="signal-desc"><strong>Đuôi tên miền:</strong> ${esc(url.tld || 'Chưa rõ')}</div>
        ${urlRows}
        ${url.brand_match?.brand ? `<div class="signal-desc"><strong>Thương hiệu liên quan:</strong> ${esc(url.brand_match.brand)}</div>` : ''}
        <div class="signal-desc">Biểu mẫu nhập liệu: ${Number(content.form_count || 0)} · gửi ra ngoài: ${Number(behavior.external_form_count || 0)}</div>
        <div class="signal-desc">Liên kết ngoài: ${Number(content.external_link_count || 0)} · mở tab mới: ${Number(behavior.new_window_link_count || 0)} · mã xử lý: ${Number(content.script_count || 0)} · khung nhúng: ${Number(content.iframe_count || 0)}</div>
        <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · tự chuyển trang: ${Number(url.meta_refresh_count || 0)} · cửa sổ bật lên: ${behavior.popup_count == null ? 'Chưa ghi nhận' : Number(behavior.popup_count)}</div>
        ${(content.external_link_domains || []).length ? `<div class="signal-desc"><strong>Tên miền ngoài được liên kết:</strong> ${esc(content.external_link_domains.join(', '))}</div>` : ''}
        ${limitationsHtml}
      </details>`;

  container.innerHTML = `
    <div class="detail-section">
      <div class="phishing-hero-head">
        <div style="min-width:0">
          <div class="phishing-domain-main">${esc(mainDomain)}</div>
          <div class="phishing-url-sub">${esc(urlDisplay)}</div>
        </div>
        <div class="phishing-hero-actions">
          <button type="button" class="trust-domain-btn" id="phishingTrustBtn" data-domain="${esc(mainDomain)}">Tin cậy</button>
          <button type="button" class="detail-rescan-btn" id="phishingRescanBtn" ${State.isScanning ? 'disabled' : ''}>Quét lại</button>
        </div>
      </div>
      ${heroSummary}
      ${headlineAdvice ? `<div class="phishing-advice-box ${effectiveLevel}">${esc(headlineAdvice)}</div>` : ''}
    </div>
    ${verificationNotice}
    <div class="detail-section">
      <div class="detail-section-title">Chi tiết phân tích trang web</div>
      <div class="phishing-checklist">
        <div class="phishing-check-item ${url.has_https ? '' : 'warn'}">
          <span class="phishing-check-label">Kết nối bảo mật</span>
          <span class="phishing-check-val">${url.has_https ? 'Có HTTPS' : 'Chưa có HTTPS'}</span>
        </div>
        <div class="phishing-check-item ${passwordCount > 0 ? 'warn' : ''}">
          <span class="phishing-check-label">Ô nhập mật khẩu</span>
          <span class="phishing-check-val">${passwordCount > 0 ? `Có (${passwordCount} biểu mẫu)` : 'Không phát hiện'}</span>
        </div>
        <div class="phishing-check-item ${feedHit ? 'danger' : ''}">
          <span class="phishing-check-label">Danh sách lừa đảo</span>
          <span class="phishing-check-val">${feedHit ? 'Trùng khớp cảnh báo!' : (heuristic ? (checklistFeedLabels[heuristic.public_url_feed_status] || 'Không trùng cảnh báo') : 'Chưa đối chiếu')}</span>
        </div>
        <div class="phishing-check-item ${isBrandSuspicious ? 'danger' : ''}">
          <span class="phishing-check-label">Giả mạo thương hiệu</span>
          <span class="phishing-check-val">${esc(brandMatchText)}</span>
        </div>
      </div>
      ${alertsInsideChecklist}
      ${reasonListHtml}
      ${techDetailsHtml}
    </div>
  `;
  document.getElementById('phishingRescanBtn')?.addEventListener('click', (event) => {
    const btn = event.currentTarget;
    btn.disabled = true;
    btn.textContent = 'Đang quét…';
    runPhishingOnly();
  });
  const trustBtn = document.getElementById('phishingTrustBtn');
  if (trustBtn && mainDomain) {
    getAllowlist().then(list => {
      const trusted = list.includes(mainDomain.toLowerCase());
      trustBtn.classList.toggle('trusted', trusted);
      trustBtn.textContent = trusted ? '✓ Đã tin cậy' : 'Tin cậy';
    });
    trustBtn.addEventListener('click', async () => {
      const nowTrusted = await toggleAllowlistDomain(mainDomain);
      trustBtn.classList.toggle('trusted', nowTrusted);
      trustBtn.textContent = nowTrusted ? '✓ Đã tin cậy' : 'Tin cậy';
      showToast(nowTrusted ? `Đã thêm ${mainDomain} vào danh sách tin cậy` : `Đã bỏ ${mainDomain} khỏi danh sách tin cậy`, 'success');
      if (State.currentTabId) {
        syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results?.phishing || null, State.results?.fusion || null);
      }
    });
  }
}

// ============================================================
// SCAN FLOW
// ============================================================
function branchResponse(fusion, branchName) {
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

function notifyScanCompleteBadge(tabId, fusion = null, phishingResult = null) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) return;
  const heuristic = phishingResult?.heuristic_analysis;
  const phishingThreat = !fusion && phishingResult && (
    String(phishingResult.classification || '').toUpperCase() === 'PHISHING'
    || heuristic?.public_url_feed_match === true
    || heuristic?.risk_level === 'CRITICAL'
    || (Array.isArray(phishingResult.model_predictions)
      && phishingResult.model_predictions.some(m => String(m?.classification || '').toUpperCase() === 'PHISHING'))
  );
  chrome.runtime.sendMessage({
    action: 'scanComplete',
    tabId,
    fusionStatus: fusion?.status || 'NO_DATA',
    multimodalDecision: fusion?.multimodal_fusion?.decision || null,
    phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,
  }).catch(() => { });
}

function scoreImageCandidate(item) {
  const width = Number(item?.width) || 0;
  const height = Number(item?.height) || 0;
  const area = width * height;
  const ratio = height > 0 ? width / height : 1;
  const alt = `${item?.alt || ''} ${item?.src || ''}`.toLowerCase();
  let weight = Math.min(area, 640000);
  if (width >= 120 && height >= 120) weight += 120000;
  if (ratio >= 0.45 && ratio <= 2.2) weight += 80000;
  if (ratio > 4 || ratio < 0.25) weight -= 150000;
  if (/\b(logo|icon|favicon|sprite|badge|emoji)\b/i.test(alt)) weight -= 160000;
  if (/\.svg(\?|$)/i.test(String(item?.src || ''))) weight -= 250000;
  return weight;
}

async function detectFaceInImageUrl(imageUrl, timeoutMs = 1300) {
  if (!imageUrl || /\.svg(\?|$)/i.test(imageUrl)) return 'no_face';
  return new Promise(resolve => {
    let settled = false;
    const done = outcome => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(outcome);
    };
    const timer = setTimeout(() => done('unknown'), timeoutMs);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = async () => {
      try {
        const w = img.naturalWidth || img.width;
        const h = img.naturalHeight || img.height;
        if (!w || !h) { done('unknown'); return; }
        const scale = Math.min(1, 320 / Math.max(w, h));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(w * scale));
        canvas.height = Math.max(1, Math.round(h * scale));
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const res = await YuNetClientFilter.hasFace(imageData);
        done(res.found ? 'face' : 'no_face');
      } catch {
        done('unknown');
      }
    };
    img.onerror = () => done('unknown');
    img.src = imageUrl;
  });
}

async function selectSmartScanImages(mediaItems, maxCount = MAX_SCAN_IMAGES) {
  const rankedByDom = selectImagesForScan(mediaItems, (mediaItems || []).length);
  const candidates = rankedByDom
    .filter(item => item.loaded !== false && !/\.svg(\?|$)/i.test(String(item.src || '')));
  if (!candidates.length) return [];

  const pool = candidates.slice(0, 15);
  const faceCandidates = [];
  const unknownCandidates = [];
  const noFaceCandidates = [];
  const budgetDeadline = Date.now() + 4500;

  for (const item of pool) {
    if (faceCandidates.length >= maxCount || Date.now() > budgetDeadline) {
      if (faceCandidates.length < maxCount) unknownCandidates.push(item);
      continue;
    }
    const status = await detectFaceInImageUrl(item.src);
    if (status === 'face') faceCandidates.push(item);
    else if (status === 'unknown') unknownCandidates.push(item);
    else noFaceCandidates.push(item);
  }

  const chosen = [...faceCandidates, ...unknownCandidates];
  if (!chosen.length) chosen.push(...noFaceCandidates.slice(0, Math.min(3, noFaceCandidates.length)));
  return chosen.slice(0, maxCount).map(item => ({ ...item }));
}

async function syncPageWarningBanner(tabId, pageUrl, phishingResult = null, fusionResult = null) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) return;
  const threshold = Number(State.settings.riskThreshold) || CONFIG.RISK_THRESHOLD;
  let domain = '';
  try { domain = new URL(pageUrl).hostname; } catch { domain = ''; }

  if (domain) {
    const allowlist = await getAllowlist();
    if (allowlist.includes(domain.toLowerCase())) {
      chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => { });
      return;
    }
  }

  const relationGraphPolicy = getRelationGraphDecision(fusionResult);
  const relationGraphIntervention = Boolean(relationGraphPolicy?.shouldWarnPage);

  const phCalibratedDanger = hasCalibratedPhishingDanger(phishingResult, threshold);

  const heuristic = phishingResult?.heuristic_analysis;
  const feedHit = heuristic?.public_url_feed_match === true;
  const heuristicCritical = heuristic && (heuristic.risk_level === 'CRITICAL'
    || (Number.isFinite(Number(heuristic.score)) && Number(heuristic.score) >= threshold));

  if (relationGraphIntervention || phCalibratedDanger || feedHit || heuristicCritical) {
    const scoreText = relationGraphIntervention
      ? `${relationGraphPolicy.badge} (đồ thị DOM)`
      : phCalibratedDanger
        ? `${Number(phishingResult.overall_score).toFixed(0)}/100`
        : `${Number(heuristic.score).toFixed(0)}/100 (sơ bộ)`;
    const level = (feedHit || phCalibratedDanger || heuristicCritical || relationGraphPolicy?.bannerLevel === 'danger')
      ? 'danger' : 'warning';
    const title = relationGraphIntervention
      ? 'Cảnh báo theo đồ thị bằng chứng DOM'
      : 'Cảnh báo rủi ro trang web';
    const summary = feedHit
      ? 'Địa chỉ trang khớp với danh sách trang lừa đảo công khai. Không nên nhập mật khẩu, mã OTP hay thông tin thanh toán.'
      : relationGraphIntervention
        ? relationGraphPolicy.summary
        : 'Phát hiện nhiều dấu hiệu rủi ro cao trên trang này. Hãy kiểm tra kỹ tên miền trước khi đăng nhập hoặc giao dịch.';
    chrome.tabs.sendMessage(tabId, {
      action: 'showWarningBanner',
      payload: { level, title, domain, scoreText, summary },
    }).catch(() => { });
  } else {
    chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => { });
  }
}

function loadAndRenderMediaScanner() {
  State.mediaNotice = '';
  discoverMedia().then(async items => {
    State.mediaItems = items;
    const cacheKey = State.currentTabId ? `media_scan_v2_${State.currentTabId}` : null;
    const cached = cacheKey ? await safeStorageGet(cacheKey) : {};
    const scan = cacheKey ? cached[cacheKey] : null;
    const cachedResults = scan?.url === State.currentUrl ? Object.entries(scan.results || {}) : [];
    State.mediaResults = new Map(cachedResults.filter(([id, result]) => items.some(item => item.id === id && item.src === result.src)));
    State.imageRegions = new Map(Object.entries(scan?.url === State.currentUrl ? scan.imageRegions || {} : {})
      .filter(([id, region]) => items.some(item => item.id === id) && isNormalizedImageRegion(region)));
    State.selectedImages.clear();
    State.selectedVideo = null;
    State.mediaMode = 'image';
    State.mediaFilter = '';
    renderMediaScanner();
  }).catch(error => {
    State.mediaItems = [];
    renderMediaScanner(`Không thể lấy danh sách media: ${error.message}`);
  });
}

function setDeepfakeDetailTab(tabName) {
  State.deepfakeDetailTab = tabName === 'report' ? 'report' : 'scanner';
  const subtabs = document.getElementById('deepfakeSubtabs');
  if (subtabs) {
    subtabs.style.display = State.scannerTabMode ? 'none' : 'flex';
    subtabs.querySelectorAll('[data-df-tab]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.dfTab === State.deepfakeDetailTab);
    });
  }
  if (State.deepfakeDetailTab === 'report') {
    renderDeepfakeDetail(State.results?.deepfake || null);
  } else {
    loadAndRenderMediaScanner();
  }
}

function openDeepfakeDetail({ preferReport = false } = {}) {
  if (!State.settings.enableDeepfake) {
    const subtabs = document.getElementById('deepfakeSubtabs');
    if (subtabs) subtabs.style.display = 'none';
    document.getElementById('deepfakeDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Tính năng đang tắt</div><div class="empty-detail-desc">Bạn đã tắt mục “Kiểm tra ảnh & video” trong Cài đặt.</div><button class="empty-detail-btn" id="openSettingsFromDf">Mở Cài đặt</button></div>`;
    document.getElementById('openSettingsFromDf')?.addEventListener('click', () => UI.showView('settingsView'));
    UI.showView('deepfakeDetailView');
    return;
  }
  const hasReport = Boolean(State.results?.deepfake && Array.isArray(State.results.deepfake.items) && State.results.deepfake.items.length > 0);
  setDeepfakeDetailTab(preferReport && hasReport ? 'report' : 'scanner');
  UI.showView('deepfakeDetailView');
}

function applyStoredScanResult(result) {
  if (!result) return;
  if (Array.isArray(result.media_meta) && !State.mediaItems.length) {
    State.mediaItems = result.media_meta;
  }
  State.results = result;
  State.isScanning = false;
  setScanProgressVisible(false);
  if (result.fusion) {
    UI.renderOverallResult(result.deepfake, result.phishing, result.fusion);
    UI.renderDeepfakeModule(result.deepfake);
    UI.renderPhishingModule(result.phishing);
    UI.renderXAI(result.deepfake, result.phishing, result.fusion);
    renderDeepfakeDetail(result.deepfake);
    renderPhishingDetail(result.phishing);
  } else if (result.phishing) {
    if (result.deepfake) {
      UI.renderDeepfakeModule(result.deepfake);
      renderDeepfakeDetail(result.deepfake);
    }
    UI.renderPhishingModule(result.phishing);
    UI.renderSingleBranchResult('phishing', result.phishing);
    UI.renderXAI(result.deepfake, result.phishing, {});
    renderPhishingDetail(result.phishing);
  } else if (result.deepfake) {
    UI.renderDeepfakeModule(result.deepfake);
    UI.renderSingleBranchResult('deepfake', result.deepfake);
    UI.renderXAI(result.deepfake, null, {});
    renderDeepfakeDetail(result.deepfake);
  }
  if (result.ts) updateLastScanTime(result.ts);
  const scanBtn = document.getElementById('scanBtn');
  if (scanBtn) {
    scanBtn.disabled = false;
    scanBtn.classList.remove('scanning');
    const span = scanBtn.querySelector('span');
    if (span) span.textContent = 'Phân tích lại';
  }
}

let pendingBackgroundScan = null;

function isLocalApiEndpoint(apiEndpoint) {
  try {
    const parsed = new URL(apiEndpoint);
    return ['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname);
  } catch {
    return false;
  }
}

async function persistPendingScanState(tabId, pageUrl, mode, stageText) {
  if (!tabId || !/^https?:\/\//i.test(pageUrl || '')) return;
  try {
    const safePage = buildSafePagePayload(pageUrl);
    await safeStorageSet({
      [`scan_state_${tabId}`]: {
        status: 'scanning',
        mode,
        url: safePage.url,
        url_metrics: safePage.dom.page_url_metrics,
        stageText,
        startedAt: Date.now(),
      },
    });
  } catch { /* Ignore invalid URLs */ }
}

function applyBackgroundScanState(scanState) {
  if (!scanState) return;
  const btn = document.getElementById('scanBtn');
  if (scanState.status === 'scanning') {
    State.isScanning = true;
    if (scanState.mode === 'phishing' || scanState.mode === 'full') {
      State.scanMode = scanState.mode;
      for (const button of document.querySelectorAll('.scan-mode')) {
        const selected = button.dataset.mode === scanState.mode && !button.disabled;
        button.classList.toggle('selected', selected);
        button.setAttribute('aria-pressed', String(selected));
      }
    }
    if (btn) {
      btn.disabled = true;
      btn.classList.add('scanning');
      const span = btn.querySelector('span');
      if (span) span.textContent = scanState.mode === 'phishing' ? 'Đang phân tích website…' : 'Đang kiểm tra trang…';
    }
    UI.setAnalyzing();
    const statusText = document.getElementById('riskStatusText');
    if (statusText && scanState.stageText) statusText.textContent = scanState.stageText;
    return;
  }
  if (scanState.status === 'error') {
    State.isScanning = false;
    setScanProgressVisible(false);
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('scanning');
      const span = btn.querySelector('span');
      if (span) span.textContent = getScanButtonLabel(State.scanMode);
    }
    const failed = { status: 'MODEL_ERROR', overall_score: null, error: scanState.error || 'Quét trang thất bại.', items: [], signals: [], xai: { factors: [] } };
    if (scanState.mode === 'phishing') {
      UI.renderPhishingModule(failed);
      UI.renderSingleBranchResult('phishing', failed);
    } else {
      UI.renderOverallResult(failed, failed, { status: 'MODEL_ERROR', recommendation: scanState.error });
      UI.renderDeepfakeModule(failed);
      UI.renderPhishingModule(failed);
    }
  }
}

function createAbortError(message = 'Đã dừng kiểm tra theo yêu cầu.') {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

function throwIfMainScanCancelled() {
  if (State.mainScanCancelled || State.mainScanAbortController?.signal?.aborted) {
    throw createAbortError();
  }
}

function sendBackgroundScan(message, signal) {
  if (signal?.aborted) return Promise.reject(createAbortError());
  return new Promise((resolve, reject) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      reject(createAbortError());
    };
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    chrome.runtime.sendMessage(message, (response) => {
      if (signal) signal.removeEventListener('abort', onAbort);
      if (settled) return;
      settled = true;
      if (chrome.runtime.lastError) {
        resolve({ ok: false, error: chrome.runtime.lastError.message });
      } else {
        resolve(response);
      }
    });
  });
}

async function runScan() {
  if (State.isScanning) return;
  if (!State.settings.enableDeepfake && !State.settings.enablePhishing) {
    document.getElementById('riskStatusText').textContent = 'Cả hai tính năng kiểm tra đang bị tắt trong Cài đặt.';
    return;
  }
  if (!State.settings.enableDeepfake && State.settings.enablePhishing) {
    await runPhishingOnly();
    return;
  }
  if (State.settings.enableDeepfake && !State.settings.enablePhishing) {
    openDeepfakeDetail({ preferReport: false });
    return;
  }
  State.isScanning = true;
  State.mainScanCancelled = false;
  State.mainScanAbortController = new AbortController();
  const btn = document.getElementById('scanBtn');
  const cancelBtn = document.getElementById('cancelMainScanBtn');
  if (cancelBtn) cancelBtn.hidden = false;
  btn.disabled = true;
  btn.classList.add('scanning');
  btn.querySelector('span').textContent = 'Đang kiểm tra…';
  UI.setAnalyzing();
  document.getElementById('riskStatusText').textContent = 'Đang chuẩn bị dữ liệu trang…';
  let activeTabId = null;
  try {
    const tab = await safeGetActiveTab();
    throwIfMainScanCancelled();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    activeTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const endpoint = `${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`;
    pendingBackgroundScan = {
      tabId: tab.id,
      pageUrl: State.currentUrl,
      mode: 'full',
      endpoint,
      detector: State.settings.deepfakeDetector || undefined,
      threshold: State.settings.riskThreshold,
      remoteConfirmed: isLocalApiEndpoint(State.settings.apiEndpoint),
      pageData: null,
      images: null,
      mediaMeta: null,
      dispatched: false,
    };
    await persistPendingScanState(tab.id, State.currentUrl, 'full', 'Đang chuẩn bị dữ liệu và sàng lọc ảnh…');
    const [media, pageData] = await Promise.all([discoverMedia(), collectPageScanInput(tab)]);
    throwIfMainScanCancelled();
    State.mediaItems = media;
    if (pendingBackgroundScan) pendingBackgroundScan.pageData = pageData;
    document.getElementById('riskStatusText').textContent = 'Đang sàng lọc ảnh phù hợp trên trang…';
    const images = (await selectSmartScanImages(media, MAX_FULL_SCAN_IMAGES)).map(selected => {
      const source = media.find(item => item.id === selected.id) || selected || {};
      return {
        id: selected.id,
        src: selected.src,
        type: selected.type,
        width: selected.width,
        height: selected.height,
        context_text: source.context_text || source.alt || '',
        context_source: source.context_source || 'NONE',
        action_text: source.action_text || '',
        dom_relation: source.dom_relation || 'NONE',
        dom_container_type: source.dom_container_type || 'none',
        direct_action_link: Boolean(source.direct_action_link),
        same_action_container: Boolean(source.same_action_container),
      };
    });
    document.getElementById('riskStatusText').textContent = 'Đang gửi dữ liệu tới dịch vụ phân tích…';
    const safePage = buildSafePagePayload(State.currentUrl, pageData.dom || {}, pageData.html_snapshot || '');
    if (!confirmRemotePageSubmission(true)) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');
    const mediaMeta = media.slice(0, 30).map(({ id, alt, title, type, src, thumbnail }) => ({
      id, alt, title, type,
      src: String(src || '').startsWith('data:') ? '' : src,
      thumbnail: String(thumbnail || '').startsWith('data:') ? '' : thumbnail,
    }));
    if (pendingBackgroundScan) {
      pendingBackgroundScan.remoteConfirmed = true;
      pendingBackgroundScan.images = images;
      pendingBackgroundScan.mediaMeta = mediaMeta;
    }
    if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage && tab.id) {
      throwIfMainScanCancelled();
      if (pendingBackgroundScan) pendingBackgroundScan.dispatched = true;
      const bgRes = await sendBackgroundScan({
        action: 'runBackgroundScan',
        tabId: tab.id,
        mode: 'full',
        endpoint,
        payload: {
          url: safePage.url,
          model_url: safePage.model_url,
          media: images,
          detector_model: State.settings.deepfakeDetector || undefined,
          content: pageData.content || '',
          html_snapshot: safePage.html_snapshot,
          dom: safePage.dom,
        },
        storedUrl: safePage.url,
        urlMetrics: safePage.dom.page_url_metrics,
        mediaMeta,
        threshold: State.settings.riskThreshold,
      }, State.mainScanAbortController?.signal);
      if (bgRes?.cancelled) throw createAbortError(bgRes.error);
      if (!bgRes?.ok) throw new Error(bgRes?.error || 'Quét trang thất bại.');
      throwIfMainScanCancelled();
      if (!bgRes.result?.ts || bgRes.result.ts !== State.results?.ts) {
        applyStoredScanResult(bgRes.result);
        showToast('Đã hoàn tất kiểm tra trang', 'success');
      }
      return;
    }

    const fusion = await ApiService.analyzeFusion(State.currentUrl, images, pageData, State.mainScanAbortController?.signal);
    if (State.mainScanCancelled) return;
    const deepfakeResult = branchResponse(fusion, 'deepfake');
    const phishingResult = branchResponse(fusion, 'phishing');
    State.results = { deepfake: deepfakeResult, phishing: phishingResult, fusion };
    UI.renderOverallResult(deepfakeResult, phishingResult, fusion);
    UI.renderDeepfakeModule(deepfakeResult);
    UI.renderPhishingModule(phishingResult);
    UI.renderXAI(deepfakeResult, phishingResult, fusion);
    renderDeepfakeDetail(deepfakeResult);
    renderPhishingDetail(phishingResult);
    const storedState = JSON.parse(JSON.stringify(State.results));
    storedState.phishing = redactPhishingResultForStorage(storedState.phishing);
    const storedBranchResponse = storedState.fusion?.phishing?.result?.metadata?.response;
    if (storedBranchResponse) {
      storedState.fusion.phishing.result.metadata.response = redactPhishingResultForStorage(storedBranchResponse);
    }
    const storedPage = safePage;
    await safeStorageSet({
      [`result_v2_${tab.id}`]: {
        ...storedState, media_meta: mediaMeta, url: storedPage.url,
        url_metrics: storedPage.dom.page_url_metrics, ts: Date.now()
      },
    });
    notifyScanCompleteBadge(tab.id, fusion, phishingResult);
    syncPageWarningBanner(tab.id, State.currentUrl, phishingResult, fusion);
    showToast('Đã hoàn tất kiểm tra trang', 'success');
  } catch (error) {
    if (State.mainScanCancelled || error?.name === 'AbortError') {
      const cancelled = { status: 'CANCELLED', overall_score: null, error: 'Đã dừng kiểm tra theo yêu cầu.', items: [], signals: [], xai: { factors: [] } };
      UI.renderOverallResult(cancelled, cancelled, { status: 'CANCELLED', recommendation: 'Đã dừng kiểm tra.' });
      UI.renderDeepfakeModule(cancelled);
      UI.renderPhishingModule(cancelled);
      showToast('Đã dừng kiểm tra', 'info');
      return;
    }
    console.error('[AI Web] Full scan failed:', error);
    if (activeTabId && typeof chrome !== 'undefined' && chrome.storage?.local) {
      chrome.storage.local.remove(`scan_state_${activeTabId}`).catch(() => { });
    }
    setScanProgressVisible(false);
    const failureStatus = error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR';
    const failedBranch = { status: failureStatus, overall_score: null, error: error.message, items: [], signals: [], xai: { factors: [] } };
    State.results = { deepfake: failedBranch, phishing: failedBranch, fusion: { status: failureStatus, recommendation: error.message } };
    UI.renderOverallResult(failedBranch, failedBranch, State.results.fusion);
    UI.renderDeepfakeModule(failedBranch);
    UI.renderPhishingModule(failedBranch);
    notifyScanCompleteBadge(activeTabId, null);
    showToast(error.message || 'Quét trang thất bại', 'error');
  } finally {
    pendingBackgroundScan = null;
    State.mainScanAbortController = null;
    if (cancelBtn) cancelBtn.hidden = true;
    setScanProgressVisible(false);
    State.isScanning = false;
    btn.disabled = false;
    btn.classList.remove('scanning');
    btn.querySelector('span').textContent = State.results ? 'Phân tích lại' : getScanButtonLabel(State.scanMode);
  }
}

async function runPhishingOnly() {
  if (State.isScanning) return;
  if (!State.settings.enablePhishing) {
    document.getElementById('riskStatusText').textContent = 'Tính năng kiểm tra trang web đang bị tắt trong Cài đặt.';
    return;
  }
  State.isScanning = true;
  State.mainScanCancelled = false;
  State.mainScanAbortController = new AbortController();
  const button = document.getElementById('scanBtn');
  const cancelBtn = document.getElementById('cancelMainScanBtn');
  if (cancelBtn) cancelBtn.hidden = false;
  if (button) button.disabled = true;
  if (button) { button.classList.add('scanning'); button.querySelector('span').textContent = 'Đang kiểm tra…'; }
  document.getElementById('riskBadge').textContent = 'Đang kiểm tra';
  document.getElementById('riskStatusDot').className = 'status-dot analyzing';
  document.getElementById('riskStatusText').textContent = 'Đang chuẩn bị dữ liệu trang…';
  setScanProgressVisible(true);
  document.getElementById('phishingStatus').innerHTML = '<div class="status-dot analyzing"></div>';
  document.getElementById('phishingBody').innerHTML = '<div class="module-skeleton"><div class="skeleton-line"></div><div class="skeleton-line short"></div></div>';
  let activeTabId = null;
  try {
    const tab = await safeGetActiveTab();
    throwIfMainScanCancelled();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    activeTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const endpoint = `${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`;
    pendingBackgroundScan = {
      tabId: tab.id,
      pageUrl: State.currentUrl,
      mode: 'phishing',
      endpoint,
      threshold: State.settings.riskThreshold,
      remoteConfirmed: isLocalApiEndpoint(State.settings.apiEndpoint),
      pageData: null,
      images: null,
      mediaMeta: [],
      dispatched: false,
    };
    await persistPendingScanState(tab.id, State.currentUrl, 'phishing', 'Đang phân tích địa chỉ & nội dung trang…');
    const pageData = await collectPageScanInput(tab);
    throwIfMainScanCancelled();
    if (pendingBackgroundScan) pendingBackgroundScan.pageData = pageData;
    const domOnly = (() => { const dom = { ...(pageData.dom || {}) }; delete dom.page_text; return dom; })();
    const safePage = buildSafePagePayload(State.currentUrl, domOnly, pageData.html_snapshot || '');
    if (!confirmRemotePageSubmission()) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');
    document.getElementById('riskStatusText').textContent = 'Đang gửi dữ liệu tới dịch vụ phân tích…';
    if (pendingBackgroundScan) pendingBackgroundScan.remoteConfirmed = true;
    if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage && tab.id) {
      throwIfMainScanCancelled();
      if (pendingBackgroundScan) pendingBackgroundScan.dispatched = true;
      const bgRes = await sendBackgroundScan({
        action: 'runBackgroundScan',
        tabId: tab.id,
        mode: 'phishing',
        endpoint,
        payload: {
          url: safePage.url,
          model_url: safePage.model_url,
          content: pageData.content || '',
          html_snapshot: safePage.html_snapshot,
          dom: safePage.dom,
        },
        storedUrl: safePage.url,
        urlMetrics: safePage.dom.page_url_metrics,
        mediaMeta: [],
        threshold: State.settings.riskThreshold,
      }, State.mainScanAbortController?.signal);
      if (bgRes?.cancelled) throw createAbortError(bgRes.error);
      if (!bgRes?.ok) throw new Error(bgRes?.error || 'Quét trang web thất bại.');
      throwIfMainScanCancelled();
      if (!bgRes.result?.ts || bgRes.result.ts !== State.results?.ts) {
        applyStoredScanResult(bgRes.result);
        showToast('Đã hoàn tất kiểm tra trang web', 'success');
      }
      return;
    }

    const result = await ApiService.analyzePhishing(State.currentUrl, pageData.content || '', domOnly, pageData.html_snapshot || '', State.mainScanAbortController?.signal);
    if (State.mainScanCancelled) return;
    State.results = { ...(State.results || {}), phishing: result, fusion: null };
    UI.renderPhishingModule(result);
    UI.renderSingleBranchResult('phishing', result);
    UI.renderXAI(State.results.deepfake, result, {});
    renderPhishingDetail(result);
    if (tab.id) {
      const storedPage = buildSafePagePayload(State.currentUrl);
      await safeStorageSet({
        [`result_v2_${tab.id}`]: {
          deepfake: State.results.deepfake || null,
          phishing: redactPhishingResultForStorage(result),
          fusion: null,
          url: storedPage.url,
          url_metrics: storedPage.dom.page_url_metrics,
          ts: Date.now(),
        },
      });
      notifyScanCompleteBadge(tab.id, null, result);
      syncPageWarningBanner(tab.id, State.currentUrl, result, null);
    }
    showToast('Đã hoàn tất kiểm tra trang web', 'success');
  } catch (error) {
    if (State.mainScanCancelled || error?.name === 'AbortError') {
      const cancelled = { status: 'CANCELLED', overall_score: null, error: 'Đã dừng kiểm tra theo yêu cầu.', signals: [] };
      UI.renderPhishingModule(cancelled);
      UI.renderSingleBranchResult('phishing', cancelled);
      showToast('Đã dừng kiểm tra trang web', 'info');
      return;
    }
    if (activeTabId && typeof chrome !== 'undefined' && chrome.storage?.local) {
      chrome.storage.local.remove(`scan_state_${activeTabId}`).catch(() => { });
    }
    setScanProgressVisible(false);
    const failed = { status: error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR', error: error.message, signals: [], items: [] };
    UI.renderPhishingModule(failed);
    UI.renderSingleBranchResult('phishing', failed);
    document.getElementById('phishingDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Quét không thành công</div><div class="empty-detail-desc">${escapeHtml(error.message)}</div></div>`;
    showToast(error.message || 'Quét trang web thất bại', 'error');
  } finally {
    pendingBackgroundScan = null;
    State.mainScanAbortController = null;
    if (cancelBtn) cancelBtn.hidden = true;
    setScanProgressVisible(false);
    State.isScanning = false;
    if (button) {
      button.disabled = false;
      button.classList.remove('scanning');
      button.querySelector('span').textContent = State.results ? 'Phân tích lại' : getScanButtonLabel(State.scanMode);
    }
  }
}

// ============================================================
// BACKEND HEALTH CHECK
// ============================================================
function syncDeepfakeDetectorOptions(health) {
  const select = document.getElementById('deepfakeDetector');
  if (!select) return;
  const configured = Array.isArray(health?.model?.configured_models)
    ? health.model.configured_models.filter(name => typeof name === 'string' && name.trim())
    : [];
  if (!configured.length) return;

  const requested = State.settings.deepfakeDetector || select.value;
  const fallback = health.model.default_detector || configured[0];
  const labels = {
    dinov2_frequency: 'DINOv2 ViT-B/14 + block-DCT · từng khuôn mặt',
    xception_frequency_v2: 'Bộ phân tích bổ sung 1',
    resnet18_best_model: 'Bộ phân tích bổ sung 2',
    dfds_efficientnet_b2: 'DFDS · EfficientNet-B2 · từng khuôn mặt · thử nghiệm',
    gend_dinov3_l: 'GenD · DINOv3 ViT-L/16 · từng khuôn mặt · thử nghiệm',
    detectra_v3_full_image_ai: 'Detectra v3 · AI toàn ảnh · thử nghiệm',
  };
  select.replaceChildren();
  configured.forEach((name, idx) => {
    const option = document.createElement('option');
    option.value = name;
    option.textContent = labels[name] || `Bộ phân tích #${idx + 1}`;
    select.appendChild(option);
  });
  select.value = configured.includes(requested) ? requested
    : configured.includes(fallback) ? fallback : configured[0];
  State.settings.deepfakeDetector = select.value;
}

async function checkBackend() {
  const dot = document.getElementById('backendDot');
  const status = document.getElementById('backendStatus');
  const offlineBanner = document.getElementById('backendOfflineBanner');

  try {
    const health = await ApiService.checkHealth(State.settings.apiEndpoint);
    syncDeepfakeDetectorOptions(health);
    dot.className = 'model-dot connected';
    if (offlineBanner) offlineBanner.hidden = true;
    const modules = health.modules || {};
    const describe = item => item?.loaded ? 'Sẵn sàng' : 'Chưa sẵn sàng';
    status.textContent = `Đã kết nối · Ảnh/video: ${describe(modules.deepfake)} · Web: ${describe(modules.phishing)}`;
    status.title = status.textContent;
    document.getElementById('deepfakeModelName').textContent = describe(modules.deepfake);
    document.getElementById('phishingModelName').textContent = describe(modules.phishing);
    return true;
  } catch {
    dot.className = 'model-dot';
    if (offlineBanner) offlineBanner.hidden = false;
    status.textContent = 'Chưa kết nối dịch vụ';
    status.title = 'Kiểm tra địa chỉ máy chủ trong phần Cài đặt.';
    document.getElementById('deepfakeModelName').textContent = 'Chưa kết nối dịch vụ';
    document.getElementById('phishingModelName').textContent = 'Chưa kết nối dịch vụ';
    return false;
  }
}

// ============================================================
// THEME, HISTORY & ALLOWLIST
// ============================================================
const THEME_STORAGE_KEY = 'trustlens_theme';
const HISTORY_STORAGE_KEY = 'trustlens_history';
const ALLOWLIST_STORAGE_KEY = 'trustlens_allowlist';

function applyTheme(theme) {
  const normalized = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = normalized;
}

async function loadTheme() {
  const stored = await safeStorageGet(THEME_STORAGE_KEY);
  if (stored[THEME_STORAGE_KEY]) {
    applyTheme(stored[THEME_STORAGE_KEY]);
    return;
  }
  const prefersDark = typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-color-scheme: dark)').matches;
  applyTheme(prefersDark ? 'dark' : 'light');
}

async function toggleTheme() {
  const current = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
  const next = current === 'dark' ? 'light' : 'dark';
  applyTheme(next);
  await safeStorageSet({ [THEME_STORAGE_KEY]: next });
}

async function getAllowlist() {
  const stored = await safeStorageGet(ALLOWLIST_STORAGE_KEY);
  const list = Array.isArray(stored[ALLOWLIST_STORAGE_KEY]) ? stored[ALLOWLIST_STORAGE_KEY] : [];
  return list.map(d => String(d || '').toLowerCase().trim()).filter(Boolean);
}

async function toggleAllowlistDomain(domain) {
  const normalized = String(domain || '').toLowerCase().trim();
  if (!normalized) return false;
  const list = await getAllowlist();
  const exists = list.includes(normalized);
  const next = exists ? list.filter(d => d !== normalized) : [normalized, ...list].slice(0, 50);
  await safeStorageSet({ [ALLOWLIST_STORAGE_KEY]: next });
  return !exists;
}

async function recordScanHistory(url, score, level, label) {
  let domain = '';
  try { domain = new URL(url).hostname; } catch { return; }
  if (!domain) return;
  const stored = await safeStorageGet(HISTORY_STORAGE_KEY);
  const prev = Array.isArray(stored[HISTORY_STORAGE_KEY]) ? stored[HISTORY_STORAGE_KEY] : [];
  const now = Date.now();
  const filtered = prev.filter(item => item.domain !== domain || (now - Number(item.ts || 0)) > 60000);
  const entry = {
    domain,
    url,
    score: Number.isFinite(Number(score)) ? Number(score) : null,
    level: level || 'safe',
    label: label || 'Đã kiểm tra',
    ts: now,
  };
  await safeStorageSet({ [HISTORY_STORAGE_KEY]: [entry, ...filtered].slice(0, 15) });
}

async function renderHistoryView() {
  const container = document.getElementById('historyContent');
  if (!container) return;
  const [histData, allowlist] = await Promise.all([
    safeStorageGet(HISTORY_STORAGE_KEY),
    getAllowlist(),
  ]);
  const history = Array.isArray(histData[HISTORY_STORAGE_KEY]) ? histData[HISTORY_STORAGE_KEY] : [];

  const formatTime = ts => {
    const d = new Date(Number(ts) || Date.now());
    const hh = String(d.getHours()).padStart(2, '0');
    const mm = String(d.getMinutes()).padStart(2, '0');
    const dd = String(d.getDate()).padStart(2, '0');
    const mo = String(d.getMonth() + 1).padStart(2, '0');
    return `${hh}:${mm} · ${dd}/${mo}`;
  };

  const historyMarkup = history.length
    ? history.map(item => {
      const scoreText = item.score !== null && Number.isFinite(Number(item.score))
        ? `${Number(item.score).toFixed(0)}/100`
        : '—';
      return `<div class="history-item">
          <div class="history-item-copy">
            <span class="history-item-domain" title="${escapeHtml(item.url || item.domain)}">${escapeHtml(item.domain)}</span>
            <span class="history-item-meta">${escapeHtml(item.label)} · ${formatTime(item.ts)}</span>
          </div>
          <span class="history-score-pill ${escapeHtml(item.level || 'safe')}">${escapeHtml(scoreText)}</span>
        </div>`;
    }).join('')
    : '<div class="empty-detail-desc">Chưa có lịch sử quét nào gần đây.</div>';

  const allowMarkup = allowlist.length
    ? allowlist.map(domain => `<div class="history-item">
        <div class="history-item-copy">
          <span class="history-item-domain">${escapeHtml(domain)}</span>
          <span class="history-item-meta">Tắt cảnh báo nổi trên trang</span>
        </div>
        <button type="button" class="history-clear-btn" data-remove-allow="${escapeHtml(domain)}">Bỏ tin cậy</button>
      </div>`).join('')
    : '<div class="empty-detail-desc">Chưa có tên miền nào trong danh sách tin cậy.</div>';

  container.innerHTML = `
    <div class="detail-section">
      <div class="history-section-head">
        <div class="detail-section-title" style="margin:0">Lịch sử quét gần đây (${history.length})</div>
        ${history.length ? '<button type="button" class="history-clear-btn" id="clearHistoryBtn">Xóa lịch sử</button>' : ''}
      </div>
      <div class="history-list">${historyMarkup}</div>
    </div>
    <div class="detail-section">
      <div class="history-section-head">
        <div class="detail-section-title" style="margin:0">Tên miền tin cậy (${allowlist.length})</div>
      </div>
      <div class="history-list">${allowMarkup}</div>
    </div>`;

  document.getElementById('clearHistoryBtn')?.addEventListener('click', async () => {
    await safeStorageSet({ [HISTORY_STORAGE_KEY]: [] });
    showToast('Đã xóa lịch sử quét', 'success');
    renderHistoryView();
  });

  container.querySelectorAll('[data-remove-allow]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const domain = btn.dataset.removeAllow;
      await toggleAllowlistDomain(domain);
      showToast(`Đã bỏ ${domain} khỏi danh sách tin cậy`, 'info');
      renderHistoryView();
    });
  });
}

// ============================================================
// SETTINGS
// ============================================================
function applyModuleSettings() {
  const dfEnabled = Boolean(State.settings.enableDeepfake);
  const phEnabled = Boolean(State.settings.enablePhishing);
  const fullBtn = document.getElementById('fullScanMode');
  const phBtn = document.getElementById('phishingScanMode');
  const dfBtn = document.getElementById('deepfakeScanMode');
  const scanBtn = document.getElementById('scanBtn');
  if (fullBtn) fullBtn.disabled = !(dfEnabled && phEnabled);
  if (phBtn) phBtn.disabled = !phEnabled;
  if (dfBtn) dfBtn.disabled = !dfEnabled;

  const disabledBanner = document.getElementById('modulesDisabledBanner');
  if (!dfEnabled && !phEnabled) {
    if (disabledBanner) disabledBanner.hidden = false;
    if (scanBtn) {
      scanBtn.disabled = true;
      scanBtn.querySelector('span').textContent = 'Đã tắt kiểm tra trong Cài đặt';
    }
    return;
  }
  if (disabledBanner) disabledBanner.hidden = true;
  if (scanBtn && !State.isScanning) scanBtn.disabled = false;
  let targetMode = State.scanMode;
  if (targetMode === 'full' && !(dfEnabled && phEnabled)) {
    targetMode = phEnabled ? 'phishing' : 'deepfake';
  } else if (targetMode === 'phishing' && !phEnabled) {
    targetMode = dfEnabled ? 'deepfake' : 'phishing';
  } else if (targetMode === 'deepfake' && !dfEnabled) {
    targetMode = phEnabled ? 'phishing' : 'deepfake';
  }
  State.scanMode = targetMode;
  for (const button of document.querySelectorAll('.scan-mode')) {
    const selected = button.dataset.mode === targetMode && !button.disabled;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  if (scanBtn && !State.isScanning) {
    scanBtn.querySelector('span').textContent = getScanButtonLabel(targetMode);
  }
}

async function loadSettings() {
  const stored = await safeStorageGet('deepguard_settings');
  if (stored.deepguard_settings) {
    Object.assign(State.settings, stored.deepguard_settings);
  }

  document.getElementById('apiEndpoint').value = State.settings.apiEndpoint;
  document.getElementById('deepfakeDetector').value = State.settings.deepfakeDetector;
  document.getElementById('toggleDeepfake').checked = State.settings.enableDeepfake;
  document.getElementById('togglePhishing').checked = State.settings.enablePhishing;
  document.getElementById('toggleAutoScan').checked = false;
  document.getElementById('toggleAutoScan').disabled = true;
  document.getElementById('toggleAutoScan').title = 'Tính năng này hiện chưa khả dụng.';
  document.getElementById('toggleXai').checked = State.settings.showXai;
  document.getElementById('riskThreshold').value = State.settings.riskThreshold;
  document.getElementById('thresholdVal').textContent = State.settings.riskThreshold;
  updateThresholdHint(State.settings.riskThreshold);
  applyModuleSettings();
}

async function saveSettings() {
  const endpointInput = document.getElementById('apiEndpoint');
  const endpointError = document.getElementById('apiEndpointError');
  const rawEndpoint = endpointInput.value.trim() || CONFIG.API_BASE_URL;
  let validEndpoint = rawEndpoint;
  try {
    const parsed = new URL(rawEndpoint);
    if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Protocol');
    validEndpoint = rawEndpoint.replace(/\/+$/, '');
    endpointInput.classList.remove('invalid');
    if (endpointError) {
      endpointError.hidden = true;
      endpointError.textContent = '';
    }
  } catch {
    endpointInput.classList.add('invalid');
    if (endpointError) {
      endpointError.textContent = 'Địa chỉ dịch vụ không hợp lệ. Cần bắt đầu bằng http:// hoặc https://';
      endpointError.hidden = false;
    }
    endpointInput.focus();
    showToast('Vui lòng kiểm tra lại địa chỉ dịch vụ phân tích', 'error');
    return;
  }

  State.settings = {
    apiEndpoint: validEndpoint,
    enableDeepfake: document.getElementById('toggleDeepfake').checked,
    enablePhishing: document.getElementById('togglePhishing').checked,
    autoScan: false,
    showXai: document.getElementById('toggleXai').checked,
    riskThreshold: parseInt(document.getElementById('riskThreshold').value, 10) || CONFIG.RISK_THRESHOLD,
    deepfakeDetector: document.getElementById('deepfakeDetector').value || State.settings.deepfakeDetector,
  };
  await safeStorageSet({ deepguard_settings: State.settings });
  applyModuleSettings();
  if (State.results) {
    if (State.results.fusion) {
      UI.renderOverallResult(State.results.deepfake, State.results.phishing, State.results.fusion);
      UI.renderDeepfakeModule(State.results.deepfake);
      UI.renderPhishingModule(State.results.phishing);
      renderDeepfakeDetail(State.results.deepfake);
      notifyScanCompleteBadge(State.currentTabId, State.results.fusion, State.results.phishing);
      syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results.phishing, State.results.fusion);
    } else if (State.results.phishing) {
      if (State.results.deepfake) {
        UI.renderDeepfakeModule(State.results.deepfake);
        renderDeepfakeDetail(State.results.deepfake);
      }
      UI.renderPhishingModule(State.results.phishing);
      UI.renderSingleBranchResult('phishing', State.results.phishing);
      notifyScanCompleteBadge(State.currentTabId, null, State.results.phishing);
      syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results.phishing, null);
    } else if (State.results.deepfake) {
      UI.renderDeepfakeModule(State.results.deepfake);
      UI.renderSingleBranchResult('deepfake', State.results.deepfake);
      renderDeepfakeDetail(State.results.deepfake);
    }
    UI.renderXAI(State.results.deepfake, State.results.phishing, State.results.fusion || {});
  }

  const btn = document.getElementById('saveSettingsBtn');
  btn.textContent = '✓ Đã lưu!';
  showToast('Đã lưu cài đặt', 'success');
  setTimeout(() => { btn.textContent = 'Lưu cài đặt'; }, 1500);
}

// ============================================================
// EVENT LISTENERS
// ============================================================
const MEDIA_SCAN_HANDOFF_ID = new URLSearchParams(window.location.search).get('mediaScanHandoff');
if (MEDIA_SCAN_HANDOFF_ID) document.documentElement.classList.add('scanner-tab');

document.addEventListener('DOMContentLoaded', async () => {
  bindImageRegionControls();
  await loadTheme();
  await loadSettings();
  // Health status should not delay opening or interacting with the popup.
  void checkBackend();
  let pendingPersistentScan = false;

  let hasCachedResult = false;
  if (MEDIA_SCAN_HANDOFF_ID) {
    try {
      pendingPersistentScan = await restoreMediaScanHandoff(MEDIA_SCAN_HANDOFF_ID);
    } catch (error) {
      State.scannerTabMode = true;
      const scannerTab = await getCurrentExtensionTab();
      State.scannerTabId = scannerTab?.id || null;
      State.mediaItems = [];
      UI.showView('deepfakeDetailView');
      renderMediaScanner(error.message);
    }
  } else {
    // Khởi tạo tab hiện tại; scan handoff mở UI riêng trong tab extension.
    try {
      const tab = await safeGetActiveTab();
      throwIfMainScanCancelled();
      if (tab?.url) {
        State.currentUrl = tab.url;
        State.currentTabId = tab.id || null;
        UI.setPageInfo(tab);

        // Load cache & trạng thái quét nền nếu có
        const resultKey = `result_v2_${tab.id}`;
        const scanKey = `scan_state_${tab.id}`;
        const cached = await safeStorageGet([resultKey, scanKey]);
        const result = cached[resultKey];
        const scanState = cached[scanKey];
        const currentPage = /^https?:\/\//i.test(tab.url) ? buildSafePagePayload(tab.url) : null;
        const cacheUrl = currentPage?.url || tab.url;
        const sameUrlShape = currentPage && JSON.stringify(result?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);
        const sameScanUrlShape = currentPage && JSON.stringify(scanState?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);
        if (scanState?.status === 'scanning' && scanState.url === cacheUrl && sameScanUrlShape && (Date.now() - Number(scanState.startedAt || 0)) < 120000) {
          hasCachedResult = true;
          applyBackgroundScanState(scanState);
        } else if (result && result.url === cacheUrl && sameUrlShape && (Date.now() - result.ts) < 300000) {
          hasCachedResult = true;
          applyStoredScanResult(result);
        } else if (scanState?.status === 'error' && scanState.url === cacheUrl && sameScanUrlShape && (Date.now() - Number(scanState.ts || 0)) < 300000) {
          hasCachedResult = true;
          applyBackgroundScanState(scanState);
        }
        if (typeof chrome !== 'undefined' && chrome.storage?.onChanged) {
          chrome.storage.onChanged.addListener((changes, areaName) => {
            if (areaName !== 'local' || State.currentTabId !== tab.id) return;
            if (changes[resultKey]?.newValue && changes[resultKey].newValue.ts !== State.results?.ts) {
              applyStoredScanResult(changes[resultKey].newValue);
              showToast('Đã hoàn tất kiểm tra trang', 'success');
            } else if (changes[scanKey]?.newValue) {
              applyBackgroundScanState(changes[scanKey].newValue);
            }
          });
        }
      }
    } catch (err) {
      console.warn('[AI Web] Tab query error:', err);
    }
  }

  if (!hasCachedResult) {
    applyModuleSettings();
  }

  // Mở Settings, History & Theme Toggle
  document.getElementById('settingsBtn').addEventListener('click', () => UI.showView('settingsView'));
  document.getElementById('themeToggleBtn')?.addEventListener('click', toggleTheme);
  document.getElementById('historyBtn')?.addEventListener('click', async () => {
    await renderHistoryView();
    UI.showView('historyView');
  });
  document.getElementById('backFromHistory')?.addEventListener('click', () => UI.showMainView());
  document.getElementById('retryBackendBtn')?.addEventListener('click', async () => {
    const ok = await checkBackend();
    showToast(ok ? 'Đã kết nối dịch vụ phân tích' : 'Vẫn chưa kết nối được dịch vụ', ok ? 'success' : 'warning');
  });
  document.getElementById('openSettingsFromBannerBtn')?.addEventListener('click', () => UI.showView('settingsView'));
  document.getElementById('openSettingsDisabledBtn')?.addEventListener('click', () => UI.showView('settingsView'));
  document.getElementById('cancelMainScanBtn')?.addEventListener('click', () => {
    State.mainScanCancelled = true;
    pendingBackgroundScan = null;
    State.mainScanAbortController?.abort();
    if (State.currentTabId && typeof chrome !== 'undefined') {
      if (chrome.runtime?.sendMessage) {
        chrome.runtime.sendMessage({ action: 'cancelBackgroundScan', tabId: State.currentTabId }, () => {
          void chrome.runtime.lastError;
        });
      }
      if (chrome.storage?.local) {
        chrome.storage.local.remove(`scan_state_${State.currentTabId}`).catch(() => { });
      }
    }
  });
  document.getElementById('apiEndpoint')?.addEventListener('input', (e) => {
    e.target.classList.remove('invalid');
    const errEl = document.getElementById('apiEndpointError');
    if (errEl) { errEl.hidden = true; errEl.textContent = ''; }
  });

  // Mở Deepfake Detail: ưu tiên hiển thị báo cáo nếu vừa quét tổng hợp, hoặc mở scanner chọn media
  document.querySelectorAll('[data-df-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      if (State.isScanning) return;
      setDeepfakeDetailTab(btn.dataset.dfTab);
    });
  });

  const modeButtons = [...document.querySelectorAll('.scan-mode')];
  const updateScanMode = mode => {
    if (State.isScanning) return;
    const targetBtn = modeButtons.find(button => button.dataset.mode === mode);
    if (targetBtn?.disabled) return;
    State.scanMode = mode;
    for (const button of modeButtons) {
      const selected = button.dataset.mode === mode;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
    document.getElementById('scanBtn').querySelector('span').textContent = getScanButtonLabel(mode);
  };
  modeButtons.forEach(button => button.addEventListener('click', () => updateScanMode(button.dataset.mode)));
  document.getElementById('scanBtn').addEventListener('click', () => {
    if (State.scanMode === 'deepfake') openDeepfakeDetail({ preferReport: false });
    else if (State.scanMode === 'phishing') runPhishingOnly();
    else runScan();
  });

  document.getElementById('deepfakeDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openDeepfakeDetail({ preferReport: true });
  });

  document.getElementById('deepfakeCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openDeepfakeDetail({ preferReport: true });
  });
  document.getElementById('deepfakeCard').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openDeepfakeDetail({ preferReport: true });
    }
  });

  // Mở Phishing Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openPhishingDetail = () => {
    if (!State.results) {
      renderPhishingDetail(null);
    } else {
      renderPhishingDetail(State.results.phishing);
    }
    UI.showView('phishingDetailView');
  };

  document.getElementById('phishingDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openPhishingDetail();
  });

  document.getElementById('phishingCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openPhishingDetail();
  });
  document.getElementById('phishingCard').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openPhishingDetail();
    }
  });

  document.getElementById('copyUrlBtn')?.addEventListener('click', async () => {
    const urlToCopy = State.currentUrl || '';
    if (!/^https?:\/\//i.test(urlToCopy)) {
      showToast('Không có địa chỉ HTTP/HTTPS để sao chép', 'warning');
      return;
    }
    try {
      await navigator.clipboard.writeText(urlToCopy);
      const copyBtn = document.getElementById('copyUrlBtn');
      copyBtn?.classList.add('copied');
      showToast('Đã sao chép địa chỉ trang', 'success');
      setTimeout(() => copyBtn?.classList.remove('copied'), 1400);
    } catch {
      showToast('Không thể sao chép địa chỉ trang', 'error');
    }
  });

  // Các nút Quay lại
  const backFromDeepfakeBtn = document.getElementById('backFromDeepfake');
  if (State.scannerTabMode && backFromDeepfakeBtn) {
    backFromDeepfakeBtn.lastChild.textContent = ' Về trang nguồn';
  }
  backFromDeepfakeBtn?.addEventListener('click', () => {
    if (State.scannerTabMode && State.currentTabId && typeof chrome !== 'undefined' && chrome.tabs?.update) {
      chrome.tabs.update(State.currentTabId, { active: true }).catch(() => { });
      return;
    }
    UI.showMainView();
  });
  document.getElementById('backFromPhishing').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromSettings').addEventListener('click', () => UI.showMainView());

  // Lưu cài đặt & Slider
  document.getElementById('saveSettingsBtn').addEventListener('click', saveSettings);
  document.getElementById('riskThreshold').addEventListener('input', (e) => {
    document.getElementById('thresholdVal').textContent = e.target.value;
    updateThresholdHint(e.target.value);
  });

  // Kiểm tra kết nối backend
  document.getElementById('testConnBtn').addEventListener('click', async () => {
    const endpoint = document.getElementById('apiEndpoint').value;
    const resultEl = document.getElementById('connResult');
    resultEl.textContent = 'Đang kiểm tra...';
    resultEl.className = 'conn-result';
    try {
      const health = await ApiService.checkHealth(endpoint);
      syncDeepfakeDetectorOptions(health);
      resultEl.textContent = '✓ Kết nối thành công';
      resultEl.className = 'conn-result success';
    } catch (error) {
      const reason = error?.name === 'TimeoutError'
        ? 'máy chủ phản hồi quá chậm.'
        : error instanceof SyntaxError
          ? 'máy chủ trả về phản hồi không phải JSON.'
          : (error?.message || 'yêu cầu bị trình duyệt chặn hoặc máy chủ không phản hồi.');
      resultEl.textContent = `✗ Không thể kết nối: ${reason}`;
      resultEl.className = 'conn-result error';
    }
  });

  // Grad-CAM Lightbox Zoom Modal
  const closeHeatmapModal = () => {
    const modal = document.getElementById('heatmapModal');
    if (modal) modal.style.display = 'none';
  };
  document.getElementById('deepfakeDetailContent')?.addEventListener('click', (e) => {
    const img = e.target.closest('img.gradcam-zoomable');
    if (!img) return;
    const modal = document.getElementById('heatmapModal');
    const modalImg = document.getElementById('heatmapModalImg');
    const captionEl = document.getElementById('heatmapModalCaption');
    if (!modal || !modalImg) return;
    modalImg.src = img.src;
    if (captionEl) captionEl.textContent = img.dataset.zoomCaption || img.alt || '';
    modal.style.display = 'flex';
  });
  document.getElementById('closeHeatmapModal')?.addEventListener('click', closeHeatmapModal);
  document.getElementById('heatmapModalBackdrop')?.addEventListener('click', closeHeatmapModal);
  const trapDialogFocus = (dialogEl, event) => {
    if (event.key !== 'Tab' || !dialogEl) return;
    const focusables = [...dialogEl.querySelectorAll('button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), [tabindex]:not([tabindex="-1"])')]
      .filter(el => el.offsetParent !== null);
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (event.shiftKey && (document.activeElement === first || !dialogEl.contains(document.activeElement))) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && (document.activeElement === last || !dialogEl.contains(document.activeElement))) {
      event.preventDefault();
      first.focus();
    }
  };
  document.addEventListener('keydown', (e) => {
    const modal = document.getElementById('heatmapModal');
    if (modal && modal.style.display === 'flex') {
      if (e.key === 'Escape') { closeHeatmapModal(); return; }
      trapDialogFocus(modal, e);
      return;
    }
    const regionDialog = document.getElementById('imageRegionDialog');
    if (regionDialog && !regionDialog.hidden) {
      if (e.key === 'Escape') { document.getElementById('cancelImageRegion')?.click(); return; }
      trapDialogFocus(regionDialog, e);
      return;
    }
    if (e.key !== 'Escape') return;
    if (!State.scannerTabMode) {
      const detailOpen = ['deepfakeDetailView', 'phishingDetailView', 'settingsView', 'historyView']
        .some(id => document.getElementById(id)?.style.display === 'flex');
      if (detailOpen) UI.showMainView();
    }
  });

  if (pendingPersistentScan) {
    window.setTimeout(() => {
      if (State.mediaMode === 'video') scanSelectedVideo();
      else scanSelectedImages();
    }, 0);
  }
});

window.addEventListener('pagehide', () => {
  if (!State.isScanning) return;
  if (pendingBackgroundScan && !pendingBackgroundScan.dispatched && pendingBackgroundScan.remoteConfirmed
    && typeof chrome !== 'undefined' && chrome.runtime?.sendMessage) {
    pendingBackgroundScan.dispatched = true;
    try {
      chrome.runtime.sendMessage({ action: 'continueBackgroundScan', ...pendingBackgroundScan }, () => {
        void chrome.runtime?.lastError;
      });
    } catch { /* Ignore unload messaging error */ }
  }
  State.mediaAbortController?.abort();
  if (State.mediaSessionId) ApiService.finishMediaSession(State.mediaSessionId);
  if (State.selectedVideo && State.currentTabId && typeof chrome !== 'undefined') {
    chrome.tabs?.sendMessage?.(State.currentTabId, { action: 'restoreVideoAfterCapture', id: State.selectedVideo }).catch(() => { });
  }
});

