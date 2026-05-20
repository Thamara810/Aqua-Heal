/* ── AquaScan - main.js ─────────────────────────────────────────────────────── */

// ── Background particles ──────────────────────────────────────────────────────
(function createParticles() {
  const container = document.getElementById('particles');
  const count = 30;
  for (let i = 0; i < count; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    const size = Math.random() * 4 + 1;
    p.style.cssText = `
      width: ${size}px;
      height: ${size}px;
      left: ${Math.random() * 100}%;
      --dur: ${Math.random() * 15 + 10}s;
      --delay: ${Math.random() * -20}s;
    `;
    container.appendChild(p);
  }
})();

// ── Navbar scroll effect ──────────────────────────────────────────────────────
window.addEventListener('scroll', () => {
  document.getElementById('navbar').classList.toggle('scrolled', window.scrollY > 20);
});

// ── State ─────────────────────────────────────────────────────────────────────
let selectedFile = null;

// ── DOM refs (Classifier only) ────────────────────────────────────────────────
const fileInput        = document.getElementById('fileInput');
const dropZone         = document.getElementById('dropZone');
const dropContent      = document.getElementById('dropContent');
const previewContainer = document.getElementById('previewContainer');
const imagePreview     = document.getElementById('imagePreview');
const analyzeBtn       = document.getElementById('analyzeBtn');
const emptyState       = document.getElementById('emptyState');
const resultContent    = document.getElementById('resultContent');
const notFishState     = document.getElementById('notFishState');
const errorState       = document.getElementById('errorState');
const errorText        = document.getElementById('errorText');

// ── Classifier Initialization ────────────────────────────────────────────────
if (fileInput) {
  fileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
  });
}

if (dropZone) {
  dropZone.addEventListener('click', (e) => {
    if (!e.target.closest('button') && (!previewContainer || previewContainer.style.display === 'none')) {
      fileInput.click();
    }
  });

  // Drag & drop
  dropZone.addEventListener('dragover', (e) => { 
    e.preventDefault(); 
    dropZone.classList.add('drag-over'); 
  });
  
  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
  });
  
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });
}

if (analyzeBtn) {
  analyzeBtn.addEventListener('click', analyzeImage);
}

function handleFile(file) {
  const allowed = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];
  if (!allowed.includes(file.type)) {
    showError('Unsupported file type. Please upload a JPG, PNG, BMP, or WEBP image.');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showError('File too large. Maximum size is 16 MB.');
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    dropContent.style.display = 'none';
    previewContainer.style.display = 'block';
    analyzeBtn.disabled = false;
    // Reset results
    showEmpty();
  };
  reader.readAsDataURL(file);
}

function resetUpload() {
  selectedFile = null;
  if (fileInput) fileInput.value = '';
  if (imagePreview) imagePreview.src = '';
  if (previewContainer) previewContainer.style.display = 'none';
  if (dropContent) dropContent.style.display = 'block';
  if (analyzeBtn) analyzeBtn.disabled = true;
  showEmpty();
}

function resetAll() {
  resetUpload();
}

// ── Analyse ───────────────────────────────────────────────────────────────────
async function analyzeImage() {
  if (!selectedFile) return;

  setLoading(true);
  showEmpty();

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const response = await fetch('/predict', { method: 'POST', body: formData });
    const data = await response.json();

    if (!response.ok || data.error) {
      showError(data.error || 'An unexpected error occurred.');
      return;
    }

    // Check if it's a fish or not
    if (data.is_fish === false) {
      renderNotFish(data);
    } else {
      renderResults(data);
    }
  } catch (err) {
    showError('Failed to connect to the server. Please try again.');
    console.error(err);
  } finally {
    setLoading(false);
  }
}

// ── Render NOT A FISH result ──────────────────────────────────────────────────
function renderNotFish(data) {
  emptyState.style.display = 'none';
  resultContent.style.display = 'none';
  errorState.style.display = 'none';
  notFishState.style.display = 'block';
  notFishState.classList.add('fade-in');

  // Show the uploaded image
  document.getElementById('notFishImage').src = 'data:image/jpeg;base64,' + data.image_preview;

  // Confidence
  document.getElementById('notFishConf').textContent = data.fish_confidence.toFixed(1) + '%';

  // Message
  document.getElementById('notFishMessage').textContent = data.message || 
    'The uploaded image does not appear to be a fish. Please upload a clear image of a fish for disease analysis.';
}

// ── Render disease results (FISH detected) ────────────────────────────────────
function renderResults(data) {
  emptyState.style.display = 'none';
  errorState.style.display = 'none';
  notFishState.style.display = 'none';
  resultContent.style.display = 'block';
  resultContent.classList.add('fade-in');

  // Fish verification banner
  document.getElementById('fishConfValue').textContent = data.fish_confidence.toFixed(1) + '% confidence';

  // Preview image (from base64 returned by server)
  document.getElementById('resultImage').src = 'data:image/jpeg;base64,' + data.image_preview;

  // Icon
  document.getElementById('predIcon').textContent = data.icon;

  // Type badge
  const typeEl = document.getElementById('predType');
  typeEl.textContent = data.disease_type;
  typeEl.className = 'pred-type-badge';

  // Severity badge
  const sevEl = document.getElementById('predSeverity');
  sevEl.textContent = 'Severity: ' + data.severity;
  sevEl.className = 'pred-severity sev-' + data.severity.toLowerCase();

  // Class name
  document.getElementById('predClass').textContent = data.predicted_class;
  document.getElementById('predClass').style.color = data.color;

  // Confidence bar (animate after short delay)
  document.getElementById('confValue').textContent = data.confidence_pct.toFixed(1) + '%';
  setTimeout(() => {
    document.getElementById('confBar').style.width = data.confidence_pct + '%';
  }, 100);

  // Description & treatment
  document.getElementById('predDesc').textContent = data.description;
  document.getElementById('predTreatment').textContent = data.treatment;

  // Probability breakdown
  renderProbabilities(data.probabilities);

  // Apply border accent to prediction card
  document.querySelector('.prediction-card').style.borderColor = data.color + '44';
}

function renderProbabilities(probabilities) {
  const list = document.getElementById('probList');
  list.innerHTML = '';

  probabilities.forEach((item, index) => {
    const pct = (item.probability * 100).toFixed(1);
    const isTop = index === 0;

    const el = document.createElement('div');
    el.className = 'prob-item';
    el.innerHTML = `
      <div class="prob-label">
        <span>${item.class}</span>
        <span>${pct}%</span>
      </div>
      <div class="prob-bar">
        <div class="prob-fill ${isTop ? 'prob-fill-top' : 'prob-fill-rest'}"
             id="pf-${index}" style="width:0%"></div>
      </div>
    `;
    list.appendChild(el);

    // Animate bars staggered
    setTimeout(() => {
      document.getElementById('pf-' + index).style.width = pct + '%';
    }, 150 + index * 80);
  });
}

// ── UI helpers ────────────────────────────────────────────────────────────────
function showEmpty() {
  if (emptyState) emptyState.style.display = 'flex';
  if (resultContent) resultContent.style.display = 'none';
  if (notFishState) notFishState.style.display = 'none';
  if (errorState) errorState.style.display = 'none';
  // Reset confidence bar
  const confBar = document.getElementById('confBar');
  if (confBar) confBar.style.width = '0%';
}

function showError(message) {
  if (emptyState) emptyState.style.display = 'none';
  if (resultContent) resultContent.style.display = 'none';
  if (notFishState) notFishState.style.display = 'none';
  if (errorState) {
    errorState.style.display = 'flex';
    if (errorText) errorText.textContent = message;
  }
}

function setLoading(isLoading) {
  if (!analyzeBtn) return;
  const btnContent = analyzeBtn.querySelector('.btn-content');
  const btnSpinner = analyzeBtn.querySelector('.btn-spinner');
  analyzeBtn.disabled = isLoading;
  if (btnContent) btnContent.style.display = isLoading ? 'none' : 'flex';
  if (btnSpinner) btnSpinner.style.display = isLoading ? 'flex' : 'none';
}

// ── Smooth scroll for CTA ────────────────────────────────────────────────────
const heroCta = document.querySelector('.hero-cta');
if (heroCta) {
  heroCta.addEventListener('click', (e) => {
    const target = document.getElementById('classifier');
    if (target) {
      e.preventDefault();
      target.scrollIntoView({ behavior: 'smooth' });
    }
  });
}

// ── Intersection observer for section animations ──────────────────────────────
const observer = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.style.opacity = '1';
      entry.target.style.transform = 'translateY(0)';
    }
  });
}, { threshold: 0.08 });

document.querySelectorAll('.disease-card, .panel, .pipeline-step').forEach(el => {
  el.style.opacity = '0';
  el.style.transform = 'translateY(24px)';
  el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
  observer.observe(el);
});

// ── Chatbot Logic ──────────────────────────────────────────────────────────────
const chatWidget = document.getElementById('chatWidget');
if (chatWidget) {
  const chatToggleBtn = document.getElementById('chatToggleBtn');
  const chatWindow = document.getElementById('chatWindow');
  const chatCloseBtn = document.getElementById('chatCloseBtn');
  const chatInput = document.getElementById('chatInput');
  const chatSendBtn = document.getElementById('chatSendBtn');
  const chatMessages = document.getElementById('chatMessages');

  // Toggle window
  chatToggleBtn.addEventListener('click', () => {
    chatWindow.classList.add('active');
    chatInput.focus();
    chatToggleBtn.style.transform = 'scale(0)';
  });

  chatCloseBtn.addEventListener('click', () => {
    chatWindow.classList.remove('active');
    chatToggleBtn.style.transform = 'scale(1)';
  });

  // Send message
  const sendMessage = async () => {
    const text = chatInput.value.trim();
    if (!text) return;

    // Add user message
    appendMessage(text, 'user');
    chatInput.value = '';
    chatSendBtn.disabled = true;

    // Add typing indicator
    const typingId = showTyping();

    // Abort the request if the server takes more than 30 seconds to respond,
    // preventing the chat window from hanging indefinitely.
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000);

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text }),
        signal: controller.signal
      });
      clearTimeout(timeoutId);
      const data = await response.json();

      removeTyping(typingId);

      if (response.ok && data.reply) {
        // Use marked.js if available to parse markdown, otherwise plain text
        const parsedReply = typeof marked !== 'undefined' ? marked.parse(data.reply) : data.reply;
        appendMessage(parsedReply, 'bot', true);
      } else {
        appendMessage(data.error || 'Oops, something went wrong!', 'bot');
      }
    } catch (err) {
      clearTimeout(timeoutId);
      removeTyping(typingId);
      if (err.name === 'AbortError') {
        appendMessage('⏱️ Request timed out. AquaBot is taking too long — please try again.', 'bot');
      } else {
        appendMessage('Sorry, I cannot connect to the server right now.', 'bot');
      }
    } finally {
      chatSendBtn.disabled = false;
      chatInput.focus();
    }
  };

  chatSendBtn.addEventListener('click', sendMessage);
  chatInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
  });

  // Helpers
  function appendMessage(content, sender, isHTML = false) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `chat-message ${sender}-message`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    if (isHTML) {
      contentDiv.innerHTML = content;
    } else {
      contentDiv.textContent = content;
    }
    
    msgDiv.appendChild(contentDiv);
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function showTyping() {
    const id = 'typing-' + Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.className = 'chat-message bot-message';
    msgDiv.id = id;
    
    msgDiv.innerHTML = `
      <div class="chat-typing">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    `;
    
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return id;
  }

  function removeTyping(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }
}
