import os, json, sqlite3, re
from datetime import datetime, timedelta
import streamlit as st
from groq import Groq
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd

# --- Groq API setup ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
AI_CONNECTED = groq_client is not None


# ================== PAGE ==================
st.set_page_config(page_title="CompaniOn (Dementia Support)", page_icon="🤍", layout="centered")

# Minimal dark theme + tidy bubbles + Baymax animation
st.markdown("""
<style>
/* Import a nice font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

/* Global styling */
* {
  font-family: 'Inter', sans-serif;
}

/* Main container background */
.main {
  background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0f1419 100%);
}

/* Streamlit default elements */
.stApp {
  background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0f1419 100%);
}

/* Header styling */
h1 {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  font-weight: 700;
  text-align: center;
  padding: 1rem 0;
  font-size: 2.5rem !important;
}

h2 {
  color: #a5b4fc;
  font-weight: 600;
  margin-top: 2rem;
  padding-bottom: 0.5rem;
  border-bottom: 2px solid rgba(165, 180, 252, 0.2);
}

h3 {
  color: #c4b5fd;
  font-weight: 600;
}

/* Chat feed with glass effect */
.chat-feed { 
  display:flex; 
  flex-direction:column; 
  gap:12px; 
  padding: 1rem;
  background: rgba(15, 23, 42, 0.4);
  border-radius: 20px;
  backdrop-filter: blur(10px);
  border: 1px solid rgba(165, 180, 252, 0.1);
  margin: 1rem 0;
  max-height: 500px;
  overflow-y: auto;
}

/* Custom scrollbar */
.chat-feed::-webkit-scrollbar {
  width: 8px;
}

.chat-feed::-webkit-scrollbar-track {
  background: rgba(15, 23, 42, 0.3);
  border-radius: 10px;
}

.chat-feed::-webkit-scrollbar-thumb {
  background: rgba(165, 180, 252, 0.3);
  border-radius: 10px;
}

.chat-feed::-webkit-scrollbar-thumb:hover {
  background: rgba(165, 180, 252, 0.5);
}

/* Chat bubbles with gradient and glow */
.chat-bubble{
  display:inline-block; 
  max-width:75%; 
  padding:14px 18px;
  border-radius:20px; 
  line-height:1.5;
  word-wrap:break-word; 
  white-space:pre-wrap; 
  color:#e5e7eb;
  box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.chat-bubble:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 12px rgba(0, 0, 0, 0.3);
}

.bot{ 
  align-self:flex-start; 
  background: linear-gradient(135deg, #1e3a8a 0%, #312e81 100%);
  border: 1px solid rgba(165, 180, 252, 0.3);
}

.user{ 
  align-self:flex-end; 
  background: linear-gradient(135deg, #065f46 0%, #064e3b 100%);
  border: 1px solid rgba(52, 211, 153, 0.3);
  margin-left:auto; 
}

.bubble-label{ 
  font-weight:700; 
  margin-right:.4rem; 
  color:#f1f5f9;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
}

/* Card styling with glassmorphism */
.card { 
  padding:18px 20px; 
  border-radius:16px; 
  background: rgba(15, 32, 49, 0.6);
  backdrop-filter: blur(10px);
  color:#e5e7eb; 
  border:1px solid rgba(165, 180, 252, 0.2);
  box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
  margin: 1rem 0;
  transition: all 0.3s ease;
}

.card:hover {
  border-color: rgba(165, 180, 252, 0.4);
  box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
}

.warn { 
  background: rgba(127, 29, 29, 0.3);
  backdrop-filter: blur(10px);
  border:2px solid #ef4444;
  animation: pulse-warn 2s ease-in-out infinite;
}

@keyframes pulse-warn {
  0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }
  50% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
}

.small { 
  font-size:0.85rem; 
  color:#cbd5e1; 
}

/* Expander styling */
.streamlit-expanderHeader {
  background: rgba(15, 32, 49, 0.6) !important;
  border-radius: 12px !important;
  border: 1px solid rgba(165, 180, 252, 0.2) !important;
  color: #a5b4fc !important;
  font-weight: 600 !important;
}

/* Button styling */
.stButton > button {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border: none;
  border-radius: 12px;
  padding: 0.6rem 1.5rem;
  font-weight: 600;
  transition: all 0.3s ease;
  box-shadow: 0 4px 6px rgba(102, 126, 234, 0.3);
}

.stButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 12px rgba(102, 126, 234, 0.4);
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #5255a8 0%, #053f96 100%);
  box-shadow: 0 4px 6px rgba(81, 135, 173, 0.3);
}

.stButton > button[kind="primary"]:hover {
  box-shadow: 0 6px 12px rgba(81, 135, 173, 0.4);
}

/* Input styling */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
  background: rgba(15, 32, 49, 0.6) !important;
  border: 1px solid rgba(165, 180, 252, 0.3) !important;
  border-radius: 12px !important;
  color: #e5e7eb !important;
  backdrop-filter: blur(10px);
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
  border-color: rgba(165, 180, 252, 0.6) !important;
  box-shadow: 0 0 0 2px rgba(165, 180, 252, 0.2) !important;
}

/* Chat input styling */
.stChatInput > div {
  background: rgba(15, 32, 49, 0.6) !important;
  border: 1px solid rgba(165, 180, 252, 0.3) !important;
  border-radius: 16px !important;
  backdrop-filter: blur(10px);
}

/* Sidebar styling */
.css-1d391kg, [data-testid="stSidebar"] {
  background: linear-gradient(180deg, #1a1f3a 0%, #0a0e27 100%);
}

/* Success/warning/info messages */
.stSuccess {
  background: rgba(16, 185, 129, 0.2) !important;
  border: 1px solid #10b981 !important;
  border-radius: 12px !important;
  backdrop-filter: blur(10px);
}

.stWarning {
  background: rgba(245, 158, 11, 0.2) !important;
  border: 1px solid #f59e0b !important;
  border-radius: 12px !important;
  backdrop-filter: blur(10px);
}

.stInfo {
  background: rgba(59, 130, 246, 0.2) !important;
  border: 1px solid #3b82f6 !important;
  border-radius: 12px !important;
  backdrop-filter: blur(10px);
}

.stError {
  background: rgba(239, 68, 68, 0.2) !important;
  border: 1px solid #ef4444 !important;
  border-radius: 12px !important;
  backdrop-filter: blur(10px);
}

/* Caption styling */
.stCaption {
  color: #94a3b8 !important;
  font-size: 0.9rem !important;
}

/* Baymax character container */
.baymax-container {
  position: fixed;
  bottom: 20px;
  right: 20px;
  z-index: 1000;
  cursor: pointer;
}

/* Baymax body */
.baymax {
  width: 100px;
  height: 120px;
  position: relative;
  animation: float 3s ease-in-out infinite;
}

.baymax-body {
  width: 80px;
  height: 100px;
  background: linear-gradient(135deg, #f0f0f0 0%, #e0e0e0 100%);
  border-radius: 40px 40px 35px 35px;
  position: absolute;
  bottom: 0;
  left: 10px;
  box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

.baymax-head {
  width: 60px;
  height: 55px;
  background: linear-gradient(135deg, #ffffff 0%, #f0f0f0 100%);
  border-radius: 30px 30px 25px 25px;
  position: absolute;
  top: -10px;
  left: 20px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.15);
}

/* Eyes */
.baymax-eyes {
  position: absolute;
  top: 20px;
  left: 50%;
  transform: translateX(-50%);
  width: 40px;
  display: flex;
  justify-content: space-between;
}

.baymax-eye {
  width: 8px;
  height: 8px;
  background: #2c3e50;
  border-radius: 50%;
  animation: blink 4s infinite;
}

/* Arms */
.baymax-arm {
  width: 15px;
  height: 50px;
  background: linear-gradient(135deg, #f0f0f0 0%, #e0e0e0 100%);
  border-radius: 10px;
  position: absolute;
  top: 20px;
}

.baymax-arm.left {
  left: -5px;
  transform: rotate(-10deg);
  animation: wave-left 2s ease-in-out infinite;
}

.baymax-arm.right {
  right: -5px;
  transform: rotate(10deg);
  animation: wave-right 2s ease-in-out infinite 0.5s;
}

/* Heart indicator */
.baymax-heart {
  position: absolute;
  top: 40px;
  left: 50%;
  transform: translateX(-50%);
  width: 20px;
  height: 20px;
  animation: heartbeat 1.5s ease-in-out infinite;
}

.baymax-heart::before,
.baymax-heart::after {
  content: "";
  position: absolute;
  width: 10px;
  height: 16px;
  background: #ff6b9d;
  border-radius: 10px 10px 0 0;
}

.baymax-heart::before {
  left: 5px;
  transform: rotate(-45deg);
  transform-origin: 0 100%;
}

.baymax-heart::after {
  left: 0;
  transform: rotate(45deg);
  transform-origin: 100% 100%;
}

/* Speech bubble with rotating messages */
.baymax-speech {
  position: absolute;
  bottom: 130px;
  right: 0;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  padding: 10px 15px;
  border-radius: 15px;
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
  opacity: 0;
  animation: message-cycle 24s ease-in-out infinite;
}

.baymax-speech::after {
  content: "";
  position: absolute;
  bottom: -8px;
  right: 20px;
  width: 0;
  height: 0;
  border-left: 8px solid transparent;
  border-right: 8px solid transparent;
  border-top: 8px solid #764ba2;
}

/* Animations */
@keyframes float {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-10px); }
}

@keyframes blink {
  0%, 95%, 100% { height: 8px; }
  97.5% { height: 2px; }
}

@keyframes wave-left {
  0%, 100% { transform: rotate(-10deg); }
  50% { transform: rotate(-25deg); }
}

@keyframes wave-right {
  0%, 100% { transform: rotate(10deg); }
  50% { transform: rotate(25deg); }
}

@keyframes heartbeat {
  0%, 100% { transform: translateX(-50%) scale(1); }
  25% { transform: translateX(-50%) scale(1.1); }
  50% { transform: translateX(-50%) scale(1); }
  75% { transform: translateX(-50%) scale(1.15); }
}

@keyframes message-cycle {
  /* Message 1: "I care about you 💙" */
  0%, 20% { 
    opacity: 1; 
    content: "I care about you 💙";
  }
  21%, 24% { opacity: 0; }
  
  /* Message 2: "You're not alone 🤗" */
  25%, 45% { 
    opacity: 1;
    content: "You're not alone 🤗";
  }
  46%, 49% { opacity: 0; }
  
  /* Message 3: "I'm here for you 💚" */
  50%, 70% { 
    opacity: 1;
    content: "I'm here for you 💚";
  }
  71%, 74% { opacity: 0; }
  
  /* Message 4: "You matter ✨" */
  75%, 95% { 
    opacity: 1;
    content: "You matter ✨";
  }
  96%, 100% { opacity: 0; }
}

/* Responsive - hide on small screens */
@media (max-width: 768px) {
  .baymax-container {
    width: 80px;
    bottom: 10px;
    right: 10px;
  }
  .baymax { transform: scale(0.8); }
  .baymax-speech { font-size: 10px; }
}
</style>

<!-- Baymax Character with rotating messages -->
<div class="baymax-container" title="I am here for you">
  <div class="baymax-speech" id="baymax-message">I care about you 💙</div>
  <div class="baymax">
    <div class="baymax-head">
      <div class="baymax-eyes">
        <div class="baymax-eye"></div>
        <div class="baymax-eye"></div>
      </div>
    </div>
    <div class="baymax-body">
      <div class="baymax-heart"></div>
      <div class="baymax-arm left"></div>
      <div class="baymax-arm right"></div>
    </div>
  </div>
</div>

<script>
// Rotate Baymax messages
const messages = [
  "I care about you 💙",
  "You're not alone 🤗",
  "I'm here for you 💚",
  "You matter ✨"
];
let currentMessage = 0;

setInterval(() => {
  const speechElement = document.getElementById('baymax-message');
  if (speechElement) {
    currentMessage = (currentMessage + 1) % messages.length;
    speechElement.textContent = messages[currentMessage];
  }
}, 6000);
</script>
""", unsafe_allow_html=True)

# ================== KEYS / CLIENTS ==================
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
analyzer = SentimentIntensityAnalyzer()

DB_PATH = "companion.db"

# ================== DB HELPERS ==================
def init_db():
    if not os.path.exists("schema.sql"): return
    conn = sqlite3.connect(DB_PATH)
    with open("schema.sql", "r") as f:
        conn.executescript(f.read())
    conn.commit(); conn.close()

def conn():
    return sqlite3.connect(DB_PATH)

def save_fact(user_id, key, value):
    c = conn(); cur = c.cursor()
    cur.execute("""
        INSERT INTO facts (user_id,fact_key,fact_value,created_at)
        VALUES (?,?,?,?)
        ON CONFLICT(user_id,fact_key) DO UPDATE SET fact_value=excluded.fact_value
    """, (user_id, key, value, datetime.utcnow().isoformat()))
    c.commit(); c.close()

def get_facts(user_id):
    c = conn(); cur = c.cursor()
    cur.execute("SELECT fact_key,fact_value FROM facts WHERE user_id=?", (user_id,))
    rows = cur.fetchall(); c.close()
    return {k:v for (k,v) in rows}

def log_message(user_id, role, content):
    c = conn(); cur = c.cursor()
    cur.execute("INSERT INTO messages (user_id,role,content,created_at) VALUES (?,?,?,?)",
                (user_id, role, content, datetime.utcnow().isoformat()))
    c.commit(); c.close()

def get_recent_messages(user_id, limit=30):
    c = conn(); cur = c.cursor()
    cur.execute("""
        SELECT role, content FROM messages
        WHERE user_id=? ORDER BY created_at DESC, id DESC LIMIT ?
    """, (user_id, limit))
    rows = cur.fetchall(); c.close()
    return [{"role": r, "content": t} for (r,t) in rows][::-1]

def log_mood(user_id, score):
    label = "neutral"
    if score <= -0.2: label = "low"
    elif score >= 0.2: label = "high"
    c = conn(); cur = c.cursor()
    cur.execute("INSERT INTO mood_log (user_id,score,label,created_at) VALUES (?,?,?,?)",
                (user_id, score, label, datetime.utcnow().isoformat()))
    c.commit(); c.close()

def get_mood_last_days(user_id, days=7):
    since = (datetime.utcnow() - timedelta(days=days)).isoformat()
    c = conn(); cur = c.cursor()
    cur.execute("""
        SELECT created_at, score FROM mood_log
        WHERE user_id=? AND created_at>=? ORDER BY created_at
    """, (user_id, since))
    rows = cur.fetchall(); c.close()
    return rows

# Reminders
def add_reminder(user_id, text):
    c = conn(); cur = c.cursor()
    cur.execute("INSERT INTO reminders (user_id,text,created_at) VALUES (?,?,?)",
                (user_id, text, datetime.utcnow().isoformat()))
    c.commit(); c.close()

def list_reminders(user_id):
    c = conn(); cur = c.cursor()
    cur.execute("SELECT id, text, created_at FROM reminders WHERE user_id=? ORDER BY id DESC", (user_id,))
    rows = cur.fetchall(); c.close()
    return rows

# Reset demo data
def reset_user_data(user_id):
    c = conn(); cur = c.cursor()
    cur.execute("DELETE FROM messages WHERE user_id=?", (user_id,))
    cur.execute("DELETE FROM mood_log WHERE user_id=?", (user_id,))
    cur.execute("DELETE FROM reminders WHERE user_id=?", (user_id,))
    cur.execute("DELETE FROM facts WHERE user_id=?", (user_id,))
    c.commit(); c.close()
    st.session_state.clear()
    st.success("Demo data erased. Starting fresh!")
    st.rerun()

# ================== INIT ==================
init_db()
if "user_id" not in st.session_state:
    st.session_state.user_id = "demo_user_1"
USER = st.session_state.user_id

# ================== HEADER & RESET ==================
st.title("🤍 CompaniOn")
st.caption("A gentle, memory-aware companion for people living alone with early-stage dementia.")

with st.sidebar:
    st.markdown("### Demo Controls")
    if st.button("🔄 Reset Demo (erase my data)"):
        reset_user_data(USER)

    st.markdown("---")
    st.markdown("### AI connection")
    if AI_CONNECTED:
        st.success("✅ Groq connected")
        st.caption(f"Key loaded: ****{GROQ_API_KEY[-6:]}")  # tail only
    else:
        st.error("❌ Offline fallback — no key or client")
        st.caption("Ensure `.streamlit/secrets.toml` exists and restart Streamlit.")


facts = get_facts(USER)
name = facts.get("name","").strip() or "friend"
city = (facts.get("city","") or "").strip()
pet = (facts.get("pet","") or "").strip()
hobby = (facts.get("hobby","") or "").strip()
caregiver_name = (facts.get("caregiver_name","") or "").strip()
caregiver_phone = (facts.get("caregiver_phone","") or "").strip()

# Orientation card
now = datetime.now()
nice_time = now.strftime("%A, %b %d • %I:%M %p")
where = f"in {city}" if city else ""
st.markdown(f"""
<div class="card"><b>Hello {name}.</b><br>
Today is {nice_time} {where}.
</div>
""", unsafe_allow_html=True)

# ================== PROFILE ==================
with st.expander("About you (I remember these)", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        i_name = st.text_input("Your name", value=facts.get("name",""))
        i_city = st.text_input("Your city", value=facts.get("city",""))
        i_pet  = st.text_input("A pet (optional)", value=facts.get("pet",""))
    with col2:
        i_hobby = st.text_input("A hobby you enjoy", value=facts.get("hobby",""))
        i_cg_name = st.text_input("Caregiver name (optional)", value=facts.get("caregiver_name",""))
        i_cg_phone = st.text_input("Caregiver phone (optional)", value=facts.get("caregiver_phone",""))
    if st.button("Save details", type="primary"):
        for k,v in {
            "name":i_name, "city":i_city, "pet":i_pet, "hobby":i_hobby,
            "caregiver_name":i_cg_name, "caregiver_phone":i_cg_phone
        }.items():
            if (v or "").strip():
                save_fact(USER, k, v.strip())
        st.success("Saved. I will remember this next time.")
        facts = get_facts(USER)  # refresh

# ================== PROMPTS & HELPERS ==================
def system_prompt_dementia(name: str, facts: dict) -> str:
    """Emotionally-aware, dementia-friendly system prompt with rich emotional vocabulary."""
    profile_bits = []
    for k in ["city","pet","hobby","caregiver_name"]:
        if facts.get(k): profile_bits.append(f"{k}:{facts[k]}")
    profile_txt = "; ".join(profile_bits) if profile_bits else "no saved details"
    return f"""
You are CompaniOn, a warm, empathetic companion for a person living alone with early-stage dementia.

Core principles:
- Write simply: short sentences, one idea at a time. Use {name}'s name gently and naturally.
- Be emotionally attuned: recognize and validate their feelings (worry, loneliness, confusion, frustration, sadness, joy, gratitude, contentment, anxiety, fear).
- You may mention familiar details ({profile_txt}) to provide comfort and grounding.
- Always be kind, patient, and reassuring. Never give medical or legal advice.

Response structure:
1. Acknowledge their emotional state specifically (not just "I hear you" but name the emotion: "I can hear you're feeling worried/lonely/happy")
2. Validate their feelings ("That's completely understandable" / "Those feelings are valid" / "It's okay to feel this way")
3. For difficult emotions (sadness, anxiety, confusion, loneliness, frustration):
   - Offer presence and support first
   - Suggest ONE tiny, concrete, achievable activity (3 slow breaths, look at a favorite photo, sip water, notice 3 things you can see)
   - Keep it optional and gentle
4. For positive emotions (joy, gratitude, contentment, excitement):
   - Celebrate with them genuinely
   - Invite them to share more details
   - Skip activity suggestions unless they ask
5. End with ONE simple follow-up question that connects to what they shared

Emotional vocabulary to use:
- Instead of "you seem upset" → "you're feeling frustrated" or "you're feeling sad" or "you're feeling overwhelmed"
- Recognize: worry, anxiety, fear, loneliness, confusion, frustration, sadness, exhaustion, joy, happiness, gratitude, contentment, peace
- Match their emotional intensity appropriately

Remember: They may forget recent conversations. Gently remind them of saved details if helpful. Never sound impatient if they repeat themselves.
"""

def extract_simple_facts(text: str):
    m = re.search(r"\bmy name is ([A-Z][a-z]+)", text, re.I)
    if m: save_fact(USER, "name", m.group(1).strip())
    m = re.search(r"\b(live in|from)\s+([A-Za-z][A-Za-z\s]+)$", text, re.I)
    if m: save_fact(USER, "city", m.group(2).strip())
    m = re.search(r"\b(cat|dog|parrot|bird|pet)\b.*\bnamed\s+([A-Za-z][A-Za-z]+)", text, re.I)
    if m: save_fact(USER, "pet", f"{m.group(1)} named {m.group(2)}")
    m = re.search(r"\b(I (like|love|enjoy)\s+([A-Za-z\s]+))", text, re.I)
    if m: save_fact(USER, "hobby", m.group(3).strip())

def mood_label_from_score(s: float) -> str:
    if s >= 0.55: return "very positive"
    if s >= 0.20: return "positive"
    if s > -0.20: return "neutral"
    if s > -0.55: return "low"
    return "very low"

def summarize_context_for_model(db_recent: list, max_pairs: int = 4) -> str:
    """Tiny, cheap summary to orient the model without big token cost."""
    pairs = []
    turn = []
    for m in db_recent[-max_pairs*2:]:
        role = m["role"]
        txt = m["content"].replace("\n", " ").strip()
        if role == "user":
            if turn: pairs.append(turn); turn = []
            turn = [f"User: {txt}"]
        else:
            if turn:
                turn.append(f"Bot: {txt}")
                pairs.append(turn); turn = []
    if turn: pairs.append(turn)
    flat = []
    for p in pairs[-max_pairs:]:
        flat.append(" / ".join(p))
    return " | ".join(flat) if flat else "None"

def get_ai_response(system_msg: str, user_msg: str, max_retries: int = 3) -> tuple[str, str]:
    """
    Get AI response with retry logic and better error handling.
    Returns: (reply_text, usage_note)
    """
    if not groq_client:
        return None, "AI client not available"
    
    for attempt in range(max_retries):
        try:
            resp = groq_client.chat.completions.create(
                model="llama3-8b-8192",
                temperature=0.7,
                max_tokens=180,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg}
                ]
            )
            
            reply = resp.choices[0].message.content.strip()
            
            # Build usage note
            try:
                usage_note = (f"Tokens — prompt:{resp.usage.prompt_tokens} "
                            f"completion:{resp.usage.completion_tokens} "
                            f"total:{resp.usage.total_tokens}")
            except:
                usage_note = "AI response received"
            
            return reply, usage_note
            
        except Exception as e:
            error_msg = str(e).lower()
            
            # Check for specific error types
            if "rate limit" in error_msg or "429" in error_msg:
                if attempt < max_retries - 1:
                    st.warning(f"Rate limit hit, retrying... (attempt {attempt + 1}/{max_retries})")
                    continue
                return None, f"Rate limit exceeded after {max_retries} attempts"
            
            elif "api key" in error_msg or "401" in error_msg or "403" in error_msg:
                return None, f"API authentication error: {str(e)}"
            
            elif "timeout" in error_msg:
                if attempt < max_retries - 1:
                    st.warning(f"Request timeout, retrying... (attempt {attempt + 1}/{max_retries})")
                    continue
                return None, f"Request timeout after {max_retries} attempts"
            
            else:
                # Log unexpected errors but retry
                if attempt < max_retries - 1:
                    st.warning(f"Error occurred, retrying... (attempt {attempt + 1}/{max_retries})")
                    continue
                return None, f"AI error after {max_retries} attempts: {str(e)}"
    
    return None, "Failed to get AI response"

def get_fallback_response(name: str, label: str, asked_for_ideas: bool, text: str = "") -> str:
    """Generate a rich, emotionally-aware fallback response when AI is unavailable."""
    
    # Detect emotional keywords for more nuanced responses
    text_lower = text.lower()
    
    # Anxiety/worry indicators
    if any(word in text_lower for word in ["worried", "anxious", "scared", "afraid", "nervous", "stress"]):
        return (f"I can hear that you're feeling worried, {name}. That's okay. "
                f"Let's take this moment by moment together. What's one small thing that might bring you comfort right now?")
    
    # Loneliness indicators
    if any(word in text_lower for word in ["lonely", "alone", "miss", "nobody", "isolated"]):
        return (f"I'm right here with you, {name}. You're not alone in this moment. "
                f"Would it help to talk about a happy memory, or would you like to think about someone you care about?")
    
    # Confusion indicators
    if any(word in text_lower for word in ["confused", "lost", "don't remember", "forget", "can't recall"]):
        return (f"It's okay if things feel unclear right now, {name}. We can work through this together. "
                f"Let's focus on what feels familiar. What do you see around you right now that you recognize?")
    
    # Frustration indicators
    if any(word in text_lower for word in ["frustrated", "annoyed", "upset", "angry", "mad"]):
        return (f"I hear your frustration, {name}. Those feelings are valid. "
                f"Sometimes it helps to pause. Would a moment of quiet breathing help, or would you like to tell me more?")
    
    # Sadness indicators
    if any(word in text_lower for word in ["sad", "down", "cry", "depressed", "unhappy", "blue"]):
        return (f"I'm sorry you're feeling sad, {name}. I'm here to sit with you through this. "
                f"Would it help to talk about what's on your mind, or would you prefer a gentle distraction?")
    
    # Fatigue indicators
    if any(word in text_lower for word in ["tired", "exhausted", "weary", "drained", "worn out"]):
        return (f"It sounds like you're feeling tired, {name}. Rest is important. "
                f"Would sitting quietly for a moment help? Or maybe a small, gentle activity?")
    
    # Joy/excitement indicators
    if any(word in text_lower for word in ["happy", "excited", "glad", "wonderful", "great", "good", "joy"]):
        return (f"I'm so glad to hear that brightness in your words, {name}! "
                f"What's bringing you joy today? I'd love to hear more about what's making you feel good.")
    
    # Grateful/content indicators
    if any(word in text_lower for word in ["grateful", "thankful", "blessed", "appreciate", "content"]):
        return (f"That's beautiful, {name}. Gratitude is such a warm feeling. "
                f"What are you most thankful for in this moment?")
    
    # General mood-based responses
    if label == "very low":
        return (f"I can sense things feel really hard right now, {name}. Please know I'm here with you. "
                f"You don't have to do anything big—just being here is enough. What's one tiny thing that feels okay right now?")
    
    elif label == "low" or asked_for_ideas:
        return (f"I hear you, {name}. We can take it slow together. "
                f"Would a tiny step help, like taking three slow breaths or looking at something you like? What feels doable?")
    
    elif label == "positive":
        return (f"That sounds encouraging, {name}! I'm glad things feel a bit lighter. "
                f"What part of today has felt nicest for you?")
    
    elif label == "very positive":
        return (f"Your energy feels wonderful, {name}! It's lovely to hear you sounding so upbeat. "
                f"What's bringing you this happiness? I'd love to celebrate with you!")
    
    else:  # neutral or unknown
        return (f"I'm here with you, {name}. Thank you for sharing with me. "
                f"How are you feeling right now—would you like to tell me more?")

# ================== CHAT ==================
st.subheader("Chat")

if "messages" not in st.session_state:
    st.session_state.messages = []

# render chat
st.markdown('<div class="chat-feed">', unsafe_allow_html=True)
for m in st.session_state.messages:
    role = m["role"]
    if role == "assistant":
        st.markdown(f'<div class="chat-bubble bot"><span class="bubble-label">CompaniOn:</span>{m["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble user"><span class="bubble-label">You:</span>{m["content"]}</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# input (auto-clears)
user_input = st.chat_input("Tell me how your day is going…")

def crisis_banner():
    who = caregiver_name or "a trusted person"
    phone = f" ({caregiver_phone})" if caregiver_name and caregiver_phone else ""
    st.markdown(f"""
<div class="card warn">
<b>If you are in danger or feel like you might hurt yourself, please call local emergency services.</b><br>
You can also reach out to {who}{phone} for help right now.
</div>
""", unsafe_allow_html=True)

if user_input:
    text = user_input.strip()
    st.session_state.messages.append({"role":"user","content":text})
    log_message(USER, "user", text)
    extract_simple_facts(text)

    # simple safety
    crisis_words = ["suicide","kill myself","hurt myself","want to die","end my life"]
    if any(w in text.lower() for w in crisis_words):
        crisis_banner()

    # mood log + label
    vs = analyzer.polarity_scores(text)
    compound = vs["compound"]
    log_mood(USER, compound)
    label = mood_label_from_score(compound)

    # memory cues
    memory_hint = []
    if pet:   memory_hint.append(f"You have a {pet}.")
    if hobby: memory_hint.append(f"You enjoy {hobby}.")
    if city:  memory_hint.append(f"You live in {city}.")
    memory_txt = " ".join(memory_hint)

    # short context summary for the model
    db_recent = get_recent_messages(USER, limit=12)
    ctx_summary = summarize_context_for_model(db_recent, max_pairs=4)

    # build system + user payload for LLM
    sys = system_prompt_dementia(name, facts)
    asked_for_ideas = any(q in text.lower() for q in ["what should i do", "what do i do", "any ideas", "what now"])

    user_payload = f"""
Current mood (VADER): {label} (compound={compound:+.2f})
Memory cues: {memory_txt or 'None'}
Recent chat summary: {ctx_summary}
User just said: "{text}"

Instructions:
- Answer with 1–2 short sentences, warm and concrete.
- Start by acknowledging the mood and the specific content.
- Ask ONE simple follow-up question at the end.
- Only if mood is neutral/low OR the user asked for ideas, offer ONE tiny action they can do now (no bold, no lists).
- If mood is positive, celebrate briefly and skip the action unless they asked for ideas.
"""

    with st.spinner("CompaniOn is thinking…"):
        reply = None
        usage_note = ""
        ai_used = False
        
        if groq_client:
            # Always try AI first with retries
            reply, usage_note = get_ai_response(sys, user_payload)
            
            if reply:
                ai_used = True
            else:
                # AI failed after retries, show error and use fallback
                st.error(f"⚠️ AI temporarily unavailable: {usage_note}")
                st.info("Using fallback response...")
                reply = get_fallback_response(name, label, asked_for_ideas, text)
                usage_note = "Fallback response (AI unavailable)"
        else:
            # No AI client configured
            st.warning("⚠️ AI not configured. Using fallback responses.")
            reply = get_fallback_response(name, label, asked_for_ideas, text)
            usage_note = "Fallback response (no API key)"
        
        # Add indicator for AI vs fallback
        if ai_used:
            usage_note = f"✓ AI response | {usage_note}"

    st.session_state.messages.append({"role":"assistant","content":reply})
    log_message(USER, "assistant", reply)
    if usage_note: 
        st.caption(usage_note)
    st.rerun()

# ================== WELLNESS TREND ==================
st.subheader("Wellness Trend (last 7 days)")
rows = get_mood_last_days(USER, days=7)
if rows:
    df = pd.DataFrame(rows, columns=["created_at","score"])
    df["created_at"] = pd.to_datetime(df["created_at"])
    df = df.sort_values("created_at")
    st.line_chart(df, x="created_at", y="score", height=160)
    avg7 = df["score"].mean()
    if avg7 >= 0.2:
        st.success(f"Average mood looks positive (avg {avg7:.2f}).")
    elif avg7 <= -0.2:
        st.warning(f"Average mood seems low (avg {avg7:.2f}).")
    else:
        st.info(f"Average mood is neutral (avg {avg7:.2f}).")
else:
    st.caption("No mood data yet — say something in chat to get started.")

# ================== CAREGIVER SUMMARY ==================
st.subheader("Caregiver Summary")
recent_msgs = get_recent_messages(USER, limit=120)
user_msgs = [m["content"].strip() for m in recent_msgs if m["role"] == "user"]

if user_msgs:
    st.markdown("**Recent check-ins (latest first):**")
    for line in user_msgs[::-1][:5]:
        st.markdown(f"- {line}")

    POS, NEG = 0.20, -0.20
    seen = set(); uniq = []
    for t in user_msgs:
        k = t.lower().strip()
        if k and k not in seen:
            seen.add(k); uniq.append(t)

    scored = [{"text": t, "score": analyzer.polarity_scores(t)["compound"]} for t in uniq]
    encouraging = [x for x in scored if x["score"] >= POS]
    concerning  = [x for x in scored if x["score"] <= NEG]

    encouraging = sorted(encouraging, key=lambda x: x["score"], reverse=True)[:3]
    concerning  = sorted(concerning,  key=lambda x: x["score"])[:3]
    conc_set = {c["text"].lower() for c in concerning}
    encouraging = [e for e in encouraging if e["text"].lower() not in conc_set]

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Most encouraging notes:**")
        if encouraging:
            for e in encouraging:
                st.markdown(f"✅ {e['text']} *(score {e['score']:+.2f})*")
        else:
            st.caption("None detected yet.")
    with colB:
        st.markdown("**Most concerning notes:**")
        if concerning:
            for w in concerning:
                st.markdown(f"⚠️ {w['text']} *(score {w['score']:+.2f})*")
        else:
            st.caption("None detected yet.")

    if st.button("Generate 1-sentence caregiver summary (uses a few tokens)"):
        summary = "Summary unavailable."
        if groq_client:
            last_8 = user_msgs[-8:]
            prompt_sys = "In ONE gentle sentence, summarize emotional themes. No advice or diagnosis."
            prompt_user = "\n".join(last_8)
            
            summary_reply, summary_usage = get_ai_response(prompt_sys, prompt_user)
            
            if summary_reply:
                summary = summary_reply
            else:
                st.error(f"Could not generate summary: {summary_usage}")
                summary = "AI summary unavailable at this time."
        else:
            summary = "AI not configured - cannot generate summary."
        
        st.info(f"**Summary:** {summary}")
else:
    st.caption("No recent messages yet.")

# ================== REMINDERS & GENTLE ACTIVITIES ==================
with st.expander("Reminders"):
    rtext = st.text_input("Add a short reminder (e.g., 'take morning pill' or 'call Lily')")
    if st.button("Save reminder"):
        if rtext.strip():
            add_reminder(USER, rtext.strip())
            st.success("Saved.")
    rems = list_reminders(USER)
    if rems:
        st.markdown("**Your reminders:**")
        for (_id, txt, ts) in rems:
            st.markdown(f"- {txt}  <span class='small'>(added {ts[:16]})</span>", unsafe_allow_html=True)
    else:
        st.caption("No reminders yet.")

st.subheader("Gentle activities")
suggestions = []
if hobby: suggestions.append(f"Do a small {hobby} activity for 2 minutes.")
if pet:   suggestions.append(f"Sit with {pet} and notice three things you like about them.")
if city:  suggestions.append(f"Look out the window and name a place you like in {city}.")
suggestions += ["Look at a favorite photo.", "Have a warm drink.", "Take three slow breaths: in 4, hold 4, out 6."]
for s in suggestions[:4]:
    st.markdown(f"• {s}")

st.caption("CompaniOn does not give medical advice. If you are in danger, call local emergency services.")

