// static/js/app.js

// --- CONFIG ---
const API = {
    predict: "/predict",
    gradients: "/explain_gradients",
    attention: "/explain_attention"
};

// --- DOM ELEMENTS ---
const textInput = document.getElementById('textInput');
const urlInput = document.getElementById('urlInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnText = document.getElementById('btnText');
const btnLoader = document.getElementById('btnLoader');
const backdrop = document.getElementById('main-backdrop');
const verdictBanner = document.getElementById('verdict-banner');
const mainVerdict = document.getElementById('main-verdict');
const confidenceVal = document.getElementById('confidence-val');

// Widgets
const domainAge = document.getElementById('domain-age');
const domainRep = document.getElementById('domain-rep');
const forensicsBadge = document.getElementById('forensics-badge');
const liveMsg = document.getElementById('live-msg');
const liveSources = document.getElementById('live-sources');

// Explanation
const showGradBtn = document.getElementById('showGradBtn');
const showAttnBtn = document.getElementById('showAttnBtn');
const explainSection = document.getElementById('explainSection');
const gridLayout = document.querySelector('.grid-layout');
const closeExplain = document.getElementById('closeExplain');
const gradContainer = document.getElementById('gradContainer');
const attnCanvas = document.getElementById('attnCanvas');

// --- EVENT LISTENERS ---
analyzeBtn.addEventListener('click', executeAnalysis);
showGradBtn.addEventListener('click', () => fetchExplanation('gradients'));
showAttnBtn.addEventListener('click', () => fetchExplanation('attention'));

closeExplain.addEventListener('click', () => {
    explainSection.classList.add('hidden');
    gridLayout.classList.remove('explain-open');
});

// --- CORE FUNCTIONS ---
async function executeAnalysis() {
    const text = textInput.value.trim();
    const url = urlInput.value.trim();
    const verify = document.getElementById('liveCheckToggle').checked;

    if (!text && !url) {
        alert("Please provide text or a URL.");
        return;
    }

    setLoading(true);
    resetInterface();

    try {
        const response = await fetch(API.predict, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text, url, verify })
        });
        
        const data = await response.json();
        
        // Update UI
        updateVerdict(data.ai_analysis);
        updateForensics(data.domain_forensics);
        updateLiveCheck(data.live_fact_check);

        if(text) {
            showGradBtn.disabled = false;
            showAttnBtn.disabled = false;
        }

    } catch (e) {
        console.error("Analysis Error:", e);
        mainVerdict.innerText = "ERROR";
        liveMsg.innerText = "System Failure: Check console for details.";
    } finally {
        setLoading(false);
    }
}

// --- EXPLAINABILITY (THE FIX) ---
async function fetchExplanation(type) {
    // 1. OPEN THE PANEL FIRST
    explainSection.classList.remove('hidden');
    gridLayout.classList.add('explain-open');
    
    const text = textInput.value;
    const endpoint = type === 'gradients' ? API.gradients : API.attention;

    // Reset view
    if (type === 'gradients') {
        gradContainer.innerHTML = '<div class="loader"></div>';
        attnCanvas.style.display = 'none';
        gradContainer.style.display = 'flex';
    } else {
        attnCanvas.style.display = 'block';
        gradContainer.style.display = 'none';
        // Clear canvas while loading
        const ctx = attnCanvas.getContext('2d');
        ctx.clearRect(0, 0, attnCanvas.width, attnCanvas.height);
    }
    
    try {
        console.log(`[Debug] Fetching ${type}...`);
        const res = await fetch(endpoint, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({text})
        });
        const data = await res.json();
        
        console.log(`[Debug] Data received:`, data);

        if (data.error) throw new Error(data.error);

        if (type === 'gradients') {
            renderGradients(data);
        } else {
            // FIX: Ensure data exists before rendering
            if (data.attention) {
                // Wait 100ms for the panel to fully open/layout to settle
                setTimeout(() => renderAttention(data.attention), 100);
            } else {
                console.error("No attention data found in response");
            }
        }
    } catch(e) {
        console.error("Explanation Error:", e);
        if(type === 'gradients') gradContainer.innerText = "Error loading data.";
    }
}

function renderAttention(data) {
    const canvas = document.getElementById('attnCanvas');
    const ctx = canvas.getContext('2d');
    
    // Safety check for width
    let w = canvas.clientWidth || explainSection.clientWidth - 40;
    let h = canvas.clientHeight || 220;

    canvas.width = w;
    canvas.height = h;

    ctx.clearRect(0, 0, w, h);
    
    if (!data.token_importance || data.token_importance.length === 0) return;

    const scores = data.token_importance;
    
    // --- SMART SCALING FIX ---
    // BERT models put huge attention on [CLS] (start) and [SEP] (end).
    // We exclude the first and last token from the 'Max' calculation 
    // so the actual words in the middle get taller.
    let meaningfulScores = scores;
    if (scores.length > 2) {
        meaningfulScores = scores.slice(1, -1); 
    }
    const maxScore = Math.max(...meaningfulScores) || 1; 

    const barW = Math.max(2, w / scores.length); 
    
    scores.forEach((val, i) => {
        // Normalize height based on the "meaningful" max
        // We cap it at 1.0 (in case [CLS] is still huge, it just hits the ceiling)
        let normalized = val / maxScore;
        if (normalized > 1) normalized = 1; 
        
        const barH = normalized * (h * 0.9); 
        
        // Draw the bar
        const gradient = ctx.createLinearGradient(0, h, 0, h - barH);
        gradient.addColorStop(0, "rgba(59, 130, 246, 0.2)"); 
        gradient.addColorStop(1, "#3b82f6");                 

        ctx.fillStyle = gradient;
        ctx.fillRect(i * barW, h - barH, barW - 1, barH);
    });
}

function renderGradients(data) {
    gradContainer.innerHTML = "";
    const max = Math.max(...data.saliency.map(Math.abs)) || 1;
    
    data.tokens.forEach((t, i) => {
        const span = document.createElement('span');
        span.className = 'token';
        span.innerText = t.replace('Ġ', '');
        
        const opacity = (data.saliency[i] / max);
        span.style.backgroundColor = `rgba(59, 130, 246, ${opacity})`; 
        span.style.color = opacity > 0.5 ? '#fff' : '#888';
        gradContainer.appendChild(span);
    });
}

// --- UTILS ---
function updateVerdict(aiData) {
    if(!aiData) return;
    const isFake = aiData.prediction.toLowerCase().includes('fake') || aiData.prediction === 'LABEL_0';
    
    verdictBanner.className = 'glass-panel verdict-banner ' + (isFake ? 'is-fake' : 'is-real');
    backdrop.className = 'glow-backdrop ' + (isFake ? 'state-danger' : 'state-safe');
    
    mainVerdict.innerText = isFake ? "DISINFORMATION DETECTED" : "CONTENT VERIFIED";
    confidenceVal.innerText = Math.round(aiData.confidence * 100) + "%";
}

function updateForensics(data) {
    if (!data) return;

    // --- FIX: Handle "Invalid" or "Hidden" domains correctly ---
    if (data.flag === "Invalid Input" || data.flag === "Hidden" || data.flag === "Unknown") {
        domainAge.innerText = "Unknown"; // Don't say "Established"
    } else {
        // Only verify age if it's a valid domain
        domainAge.innerText = data.details.includes("days ago") ? "< 1 Month" : "Established";
    }

    domainRep.innerText = Math.round(data.score * 100) + "/100";
    forensicsBadge.innerText = data.flag;
    
    // Style the pill
    forensicsBadge.className = 'status-pill'; 
    if (data.score < 0.4) forensicsBadge.classList.add('red');
    else if (data.score > 0.7) forensicsBadge.classList.add('green');
    else forensicsBadge.classList.add('gray');
}

function updateLiveCheck(data) {
    liveSources.innerHTML = "";
    if (!data) return;
    liveMsg.innerText = data.analysis;
    data.sources.forEach(src => {
        const li = document.createElement('li');
        li.innerHTML = `<a href="${src.url}" target="_blank">${src.source}: ${src.title}</a>`;
        liveSources.appendChild(li);
    });
}

function setLoading(state) {
    analyzeBtn.disabled = state;
    btnText.classList.toggle('hidden', state);
    btnLoader.classList.toggle('hidden', !state);
}

function resetInterface() {
    mainVerdict.innerText = "ANALYZING...";
    confidenceVal.innerText = "--";
    verdictBanner.className = 'glass-panel verdict-banner';
    backdrop.className = 'glow-backdrop';
}