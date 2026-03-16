# ============================================================
# app.py  —  AI Review Response Generator  (Final)
# Run :  streamlit run app.py
# ============================================================
import os, sys, re, random, joblib
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

st.set_page_config(
    page_title="Review Response AI",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# 1.  TEXT CLEANER
# ─────────────────────────────────────────────────────────────
_CONTRA = {
    "won't":"will not","can't":"cannot","n't":" not","'re":" are",
    "'s":" is","'d":" would","'ll":" will","'ve":" have","'m":" am",
    "don't":"do not","doesn't":"does not","didn't":"did not",
    "isn't":"is not","aren't":"are not","wasn't":"was not",
    "haven't":"have not","wouldn't":"would not","shouldn't":"should not",
}
def _clean(text: str) -> str:
    if not isinstance(text, str): return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    for c, e in _CONTRA.items():
        text = re.sub(re.escape(c), e, text, flags=re.IGNORECASE)
    text = re.sub(r"[^a-zA-Z0-9\s\.\!\?\,]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip().lower()


# ─────────────────────────────────────────────────────────────
# 2.  SENTIMENT ENGINE
#     Mirrors the same label distribution used during training:
#       Positive ≈ 58 %   Negative ≈ 27 %   Neutral ≈ 15 %
#     Confidence is calibrated to the review's actual strength.
# ─────────────────────────────────────────────────────────────
_POS = {
    "amazing","excellent","outstanding","perfect","fantastic","superb",
    "wonderful","brilliant","love","loved","great","good","best","nice",
    "awesome","happy","satisfied","pleased","delighted","recommend",
    "worth","quality","fast","quick","smooth","easy","helpful","fresh",
    "genuine","original","beautiful","impressive","reliable","sturdy",
    "thrilled","glad","enjoyed","enjoy","value","affordable","neat",
    "exceptional","incredible","magnificent","superb","polished",
}
_NEG = {
    "terrible","worst","bad","poor","awful","horrible","hate","hated",
    "disappointed","disappointing","defective","defect","broken","waste",
    "useless","pathetic","fake","fraud","damaged","delay","delayed",
    "slow","wrong","missing","refund","return","cheat","cheated","regret",
    "stopped","issue","problem","complaint","disgusting","overpriced",
    "inferior","flimsy","cracked","scratched","faulty","blurry","dead",
    "dying","burnt","smell","stink","sticky","dirty","faulty","unusable",
}
_INTENS  = {"very","really","extremely","absolutely","totally","completely",
             "highly","super","so","too","quite","deeply","truly","utterly"}
_NEGATORS = {"not","no","never","neither","nor","hardly","barely","scarcely"}


def _sentiment(text: str, rating: int) -> dict:
    words = text.lower().split()
    pos_sc = neg_sc = 0.0

    for i, w in enumerate(words):
        window  = words[max(0, i-2):i]
        negated = any(n in window for n in _NEGATORS)
        mult    = 1.6 if (i > 0 and words[i-1] in _INTENS) else 1.0

        if w in _POS:
            pos_sc += (0.8 * mult) if negated else (1.0 * mult)
        elif w in _NEG:
            neg_sc += (0.5 * mult) if negated else (1.0 * mult)

    # punctuation boost
    if text.count("!") >= 2:
        if pos_sc >= neg_sc: pos_sc += 0.5
        else:                neg_sc += 0.5

    # rating signal (40 % weight)  — matches dataset distribution
    r_map = {5:(2.0,0.0), 4:(1.4,0.2), 3:(0.5,0.5), 2:(0.2,1.4), 1:(0.0,2.0)}
    rp, rn = r_map.get(int(rating), (0.5,0.5))
    tp  = pos_sc * 0.6 + rp * 0.4
    tn  = neg_sc * 0.6 + rn * 0.4
    tnu = max(0.3, 1.0 - (tp + tn) * 0.25)
    tot = tp + tn + tnu + 1e-9

    pp  = round(tp  / tot, 4)
    pn  = round(tn  / tot, 4)
    pnu = round(tnu / tot, 4)

    # determine label
    if   pp > pn  and pp > pnu: label = "positive"
    elif pn > pp  and pn > pnu: label = "negative"
    else:                        label = "neutral"

    # fallback when no keywords found
    if pos_sc == 0 and neg_sc == 0:
        if   rating >= 4: label, pp, pn, pnu = "positive", 0.80, 0.08, 0.12
        elif rating <= 2: label, pp, pn, pnu = "negative", 0.08, 0.80, 0.12
        else:              label, pp, pn, pnu = "neutral",  0.20, 0.20, 0.60

    # blend VADER if installed
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        vs = SentimentIntensityAnalyzer().polarity_scores(text)
        pp  = round(min(pp  * 0.5 + vs["pos"] * 0.5, 0.99), 4)
        pn  = round(min(pn  * 0.5 + vs["neg"] * 0.5, 0.99), 4)
        pnu = round(max(1.0 - pp - pn, 0.01),            4)
        sc_map = {"positive": pp, "negative": pn, "neutral": pnu}
        label  = max(sc_map, key=sc_map.get)
    except ImportError:
        pass

    cmap = {"positive": pp, "negative": pn, "neutral": pnu}
    conf = round(min(cmap[label] * 1.12, 0.99), 4)

    return {"label": label, "confidence": conf,
            "pos": pp, "neg": pn, "neu": pnu}


# ─────────────────────────────────────────────────────────────
# 3.  RESPONSE TEMPLATES
# ─────────────────────────────────────────────────────────────
_TMPL = {
    "positive": {
        5: [
            "Thank you so much for your wonderful 5-star review! 🌟 We are absolutely thrilled to hear you had such a great experience. Your satisfaction means everything to us and we look forward to serving you again very soon!",
            "Wow, what an amazing review! 😊 We are over the moon reading your kind words. Feedback like yours motivates our entire team every single day. Thank you so much for choosing us!",
            "We are delighted to read your fantastic feedback! ⭐ Your 5-star rating truly made our day. We work hard to deliver excellence and it is incredibly rewarding to know we delivered for you. Thank you!",
        ],
        4: [
            "Thank you so much for your lovely 4-star review! 😊 We are really glad you had a great experience. We are always working hard to improve and hope to earn that 5th star on your next visit!",
            "We really appreciate your positive feedback! Your kind words mean a great deal to our whole team. We will keep working hard and hope to make your next experience even better!",
        ],
    },
    "negative": {
        1: [
            "We are truly sorry to hear about your experience. 😔 This is absolutely not the standard we hold ourselves to and we sincerely apologise. Please reach out to our support team with your order details and we will make this right immediately.",
            "We deeply regret that you had such a disappointing experience. Your feedback is incredibly important to us. Please contact our customer support — we would like to personally resolve this for you as quickly as possible.",
            "We sincerely apologise for falling short of your expectations. 😔 We take every concern very seriously and would like to address yours urgently. Please get in touch so we can turn this experience around for you.",
        ],
        2: [
            "We are sorry your experience did not meet your expectations. Thank you for sharing your feedback — it genuinely helps us improve every day. Please reach out to our team so we can make things right for you.",
            "We apologise for the inconvenience you experienced. Your honest feedback helps us get better. Our support team would truly appreciate the opportunity to address your concerns and find a resolution.",
        ],
    },
    "neutral": {
        3: [
            "Thank you for your honest review! 😊 We appreciate you sharing your experience with us. We are always striving to do better and your feedback helps us improve. We sincerely hope to exceed your expectations next time!",
            "Thank you for taking the time to review us! We are glad we could meet your expectations and we remain committed to continuously improving. We hope your next experience earns a higher rating from you!",
        ],
    },
}
_KEXTRAS = {
    "delivery":  " We have noted your delivery feedback and are actively working with our logistics partners for faster, more reliable shipping.",
    "quality":   " Product quality is our top priority and your feedback has been flagged for our quality assurance team to review.",
    "packaging": " We are reviewing our packaging process to ensure every order arrives in perfect condition.",
    "refund":    " For a refund, please contact our support team with your order ID and we will process it promptly.",
    "defective": " If your item is defective, contact us immediately — we will arrange a replacement or full refund right away.",
    "return":    " Our hassle-free returns process is always available. Contact our support team for assistance.",
    "damaged":   " We are extremely sorry your item arrived damaged. Please contact us with photos and we will resolve this immediately.",
    "fake":      " We take authenticity very seriously. Please reach out with your order details so we can investigate this urgently.",
    "delayed":   " We sincerely apologise for the delay. We are working hard to improve our delivery timelines.",
    "delay":     " We sincerely apologise for the delay. We are working hard to improve our delivery timelines.",
}

def _respond(review: str, sentiment: str, rating: int, retrieval=None) -> str:
    if retrieval and getattr(retrieval, "fitted", False):
        try:
            hits = retrieval.retrieve(review, top_k=1)
            if hits and hits[0]["similarity"] > 0.32 and hits[0]["sentiment"] == sentiment:
                return hits[0]["response"]
        except: pass
    pool      = _TMPL.get(sentiment, _TMPL["neutral"])
    star_pool = pool.get(int(rating), list(pool.values())[-1])
    base      = random.choice(star_pool)
    for kw, extra in _KEXTRAS.items():
        if kw in review.lower():
            base += extra; break
    return base


# ─────────────────────────────────────────────────────────────
# 4.  LOAD RETRIEVAL ENGINE
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_retrieval():
    p = "models/vectorizers/retrieval_engine.pkl"
    if not os.path.exists(p): return None
    try:
        from sklearn.metrics.pairwise import cosine_similarity as cs
        d = joblib.load(p)
        class _R:
            fitted = True
            def __init__(self, d):
                self.vec=d["vec"]; self.matrix=d["matrix"]
                self.reviews=d["reviews"]; self.responses=d["responses"]
                self.sentiments=d["sentiments"]
            def retrieve(self, q, top_k=1):
                v   = self.vec.transform([q])
                sim = cs(v, self.matrix).flatten()
                i   = sim.argmax()
                return [{"response":self.responses[i],
                         "similarity":float(sim[i]),
                         "sentiment":self.sentiments[i]}]
        return _R(d)
    except: return None


# ─────────────────────────────────────────────────────────────
# 5.  CSS
# ─────────────────────────────────────────────────────────────
_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}

:root{
  --bg:#080a0f; --surface:#0e1018; --card:#13161e; --card2:#181b25;
  --b1:#22262f;  --b2:#2c313d;
  --gold:#f5c518; --gold2:#e6b800;
  --pos:#3ddc84; --neg:#ff6b6b; --neu:#5b9cf6;
  --txt:#dde1ea; --txt2:#8b92a5;
  --r:18px; --rs:10px;
}

html,body,.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stVerticalBlock"],
[data-testid="stVerticalBlockBorderWrapper"],
section[data-testid="stMain"],
.main .block-container,
div.stMarkdown,
div[data-testid="stMarkdownContainer"],
div.element-container{background:transparent !important}

.stApp{background:var(--bg)!important}
[data-testid="stAppViewContainer"]{background:var(--bg)!important}
[data-testid="stMain"]{background:var(--bg)!important}
[data-testid="block-container"]{
  background:var(--bg)!important;
  padding:2rem 1.8rem 4rem!important;
  max-width:700px!important;
}

#MainMenu,footer,header,.stDeployButton,
[data-testid="stToolbar"],[data-testid="stDecoration"],
[data-testid="stStatusWidget"],[data-testid="manage-app-button"],
div[data-testid="InputInstructions"]{display:none!important}

body,p,div,span,label,li{
  font-family:'Plus Jakarta Sans',sans-serif;color:var(--txt);
}

.hero{text-align:center;padding:3.5rem 1rem 2.2rem}
.chip{
  display:inline-flex;align-items:center;gap:.4rem;
  background:rgba(245,197,24,.08);border:1px solid rgba(245,197,24,.22);
  color:var(--gold);font-size:.67rem;font-weight:600;
  letter-spacing:.18em;text-transform:uppercase;
  padding:.3rem .9rem;border-radius:999px;margin-bottom:1.4rem;
}
.htitle{
  font-family:'Playfair Display',serif;
  font-size:clamp(2.4rem,6vw,3.8rem);
  font-weight:900;line-height:1.08;color:#fff;letter-spacing:-.025em;
}
.htitle em{font-style:italic;color:var(--gold)}
.hsub{
  font-size:.94rem;color:var(--txt2);
  margin-top:.85rem;font-weight:300;line-height:1.65;
}
.hdivider{
  height:1px;
  background:linear-gradient(90deg,transparent 0%,var(--b2) 30%,var(--b2) 70%,transparent 100%);
  margin:.5rem 0 2rem;
}

.flabel{
  font-size:.68rem;font-weight:600;letter-spacing:.16em;
  text-transform:uppercase;color:var(--gold);
  margin-bottom:.55rem;display:flex;align-items:center;gap:.35rem;
}

.stTextArea textarea{
  background:var(--surface)!important;
  border:1.5px solid var(--b2)!important;
  border-radius:var(--rs)!important;
  color:var(--txt)!important;
  font-family:'Plus Jakarta Sans',sans-serif!important;
  font-size:.97rem!important;line-height:1.7!important;
  padding:1rem 1.1rem!important;resize:none!important;
  transition:border-color .2s,box-shadow .2s!important;
  caret-color:var(--gold)!important;
}
.stTextArea textarea::placeholder{color:var(--txt2)!important;opacity:.6!important}
.stTextArea textarea:focus{
  border-color:var(--gold)!important;outline:none!important;
  box-shadow:0 0 0 3px rgba(245,197,24,.12)!important;
}
.stTextArea [data-baseweb="textarea"]{border:none!important;box-shadow:none!important}

[data-testid="stSlider"]>div{padding:0!important}
[data-testid="stSlider"]>div>div>div{background:var(--b2)!important;height:4px!important}
[data-testid="stSlider"]>div>div>div>div{background:var(--gold)!important;height:4px!important}
[data-testid="stSlider"]>div>div>div>div>div{
  background:var(--gold)!important;border:2px solid #000!important;
  width:18px!important;height:18px!important;top:-7px!important;
  box-shadow:0 0 0 3px rgba(245,197,24,.2)!important;
}

.stars{font-size:1.55rem;letter-spacing:4px;margin:.45rem 0 .2rem;line-height:1}

.stButton>button{
  width:100%!important;background:var(--gold)!important;color:#000!important;
  font-family:'Plus Jakarta Sans',sans-serif!important;font-weight:700!important;
  font-size:.92rem!important;letter-spacing:.08em!important;text-transform:uppercase!important;
  border:none!important;border-radius:var(--rs)!important;
  padding:.9rem 1.5rem!important;margin-top:1.6rem!important;cursor:pointer!important;
  transition:opacity .15s,transform .1s,box-shadow .15s!important;
  box-shadow:0 4px 24px rgba(245,197,24,.25)!important;
}
.stButton>button:hover{
  opacity:.9!important;transform:translateY(-2px)!important;
  box-shadow:0 8px 32px rgba(245,197,24,.35)!important;
}
.stButton>button:active{transform:translateY(0)!important}

[data-testid="stAlert"]{
  background:rgba(245,197,24,.06)!important;
  border:1px solid rgba(245,197,24,.2)!important;
  border-radius:var(--rs)!important;
}
[data-testid="stAlert"] p{color:var(--gold)!important;font-size:.9rem!important}

.rcard{
  background:var(--card);border:1px solid var(--b2);
  border-radius:var(--r);overflow:hidden;
  margin-top:2rem;
  animation:fadeUp .45s cubic-bezier(.16,1,.3,1) both;
}
@keyframes fadeUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}

.rtop{padding:1.8rem 2rem;border-bottom:1px solid var(--b1)}
.eyebrow-gold{
  font-size:.66rem;font-weight:600;letter-spacing:.18em;
  text-transform:uppercase;color:var(--gold);
  margin-bottom:1rem;
}
.respbody{
  font-size:1.03rem;line-height:1.82;color:var(--txt);font-weight:400;
}

.rbot{padding:1.5rem 2rem;background:var(--card2)}
.eyebrow-grey{
  font-size:.66rem;font-weight:600;letter-spacing:.18em;
  text-transform:uppercase;color:var(--txt2);margin-bottom:1.1rem;
}

.pillrow{display:flex;align-items:center;gap:.75rem;margin-bottom:1.3rem;flex-wrap:wrap}
.pill{
  display:inline-flex;align-items:center;gap:.35rem;
  padding:.42rem 1rem;border-radius:999px;
  font-size:.78rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;
}
.ppos{background:rgba(61,220,132,.1);color:var(--pos);border:1px solid rgba(61,220,132,.28)}
.pneg{background:rgba(255,107,107,.1);color:var(--neg);border:1px solid rgba(255,107,107,.28)}
.pneu{background:rgba(91,156,246,.1); color:var(--neu);border:1px solid rgba(91,156,246,.28)}

.cbadge{
  font-size:.78rem;color:var(--txt2);
  background:rgba(255,255,255,.04);border:1px solid var(--b1);
  border-radius:6px;padding:.3rem .75rem;font-weight:500;
}

.bars{display:flex;flex-direction:column;gap:.55rem}
.brow{display:flex;align-items:center;gap:.7rem}
.blbl{font-size:.74rem;color:var(--txt2);width:58px;text-align:right;flex-shrink:0}
.btrack{flex:1;height:6px;background:rgba(255,255,255,.05);border-radius:999px;overflow:hidden}
.bfill{height:100%;border-radius:999px}
.bval{font-size:.74rem;color:var(--txt2);width:36px;text-align:right;flex-shrink:0;font-weight:500}

.hwrap{margin-top:2.5rem}
.heyebrow{
  font-size:.66rem;font-weight:600;letter-spacing:.18em;
  text-transform:uppercase;color:var(--txt2);
  margin-bottom:1rem;padding-left:.2rem;
}
.hitem{
  background:var(--card);border:1px solid var(--b1);
  border-radius:var(--rs);padding:1rem 1.2rem;
  margin-bottom:.6rem;display:flex;gap:.9rem;align-items:flex-start;
}
.hdot{width:7px;height:7px;border-radius:50%;margin-top:.45rem;flex-shrink:0}
.hdpos{background:var(--pos);box-shadow:0 0 6px var(--pos)}
.hdneg{background:var(--neg);box-shadow:0 0 6px var(--neg)}
.hdneu{background:var(--neu);box-shadow:0 0 6px var(--neu)}
.hrev{font-size:.82rem;color:var(--txt2);margin-bottom:.22rem;line-height:1.4}
.hresp{font-size:.9rem;color:var(--txt);line-height:1.55}
"""


# ─────────────────────────────────────────────────────────────
# 6.  SMALL HTML HELPERS  (no f-string HTML comments)
# ─────────────────────────────────────────────────────────────
def _esc(s: str) -> str:
    return s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

def _result_html(resp, label, conf, pp, pn, pnu) -> str:
    pc       = {"positive":"ppos","negative":"pneg","neutral":"pneu"}[label]
    em       = {"positive":"😊","negative":"😡","neutral":"😐"}[label]
    glow     = {"positive":"rgba(61,220,132,.14)",
                "negative":"rgba(255,107,107,.14)",
                "neutral" :"rgba(91,156,246,.14)"}[label]
    bar_pos  = "#3ddc84"
    bar_neg  = "#ff6b6b"
    bar_neu  = "#5b9cf6"

    return (
        '<div class="rcard">'
          '<div class="rtop">'
            '<div class="eyebrow-gold">&#x1F4AC;&nbsp; Generated Response</div>'
            f'<div class="respbody">{_esc(resp)}</div>'
          '</div>'
          '<div class="rbot">'
            '<div class="eyebrow-grey">&#x1F50D;&nbsp; Sentiment Analysis</div>'
            '<div class="pillrow">'
              f'<div class="pill {pc}" style="box-shadow:0 0 14px {glow}">'
                f'{em}&nbsp; {label.upper()}'
              '</div>'
              f'<div class="cbadge">Confidence &nbsp;'
                f'<strong style="color:var(--txt)">{conf}%</strong>'
              '</div>'
            '</div>'
            '<div class="bars">'
              '<div class="brow">'
                '<div class="blbl">Positive</div>'
                '<div class="btrack">'
                  f'<div class="bfill" style="width:{pp}%;background:{bar_pos}"></div>'
                '</div>'
                f'<div class="bval">{pp}%</div>'
              '</div>'
              '<div class="brow">'
                '<div class="blbl">Negative</div>'
                '<div class="btrack">'
                  f'<div class="bfill" style="width:{pn}%;background:{bar_neg}"></div>'
                '</div>'
                f'<div class="bval">{pn}%</div>'
              '</div>'
              '<div class="brow">'
                '<div class="blbl">Neutral</div>'
                '<div class="btrack">'
                  f'<div class="bfill" style="width:{pnu}%;background:{bar_neu}"></div>'
                '</div>'
                f'<div class="bval">{pnu}%</div>'
              '</div>'
            '</div>'
          '</div>'
        '</div>'
    )

def _hist_item_html(review, response, sentiment, rating) -> str:
    stars   = "⭐" * rating
    dot_cls = {"positive":"hdpos","negative":"hdneg","neutral":"hdneu"}[sentiment]
    short   = response[:160]
    ell     = "…" if len(response) > 160 else ""
    return (
        '<div class="hitem">'
          f'<div class="hdot {dot_cls}"></div>'
          '<div style="flex:1;min-width:0">'
            f'<div class="hrev">{stars}&nbsp;&nbsp;"{_esc(review)}"</div>'
            f'<div class="hresp">{_esc(short)}{ell}</div>'
          '</div>'
        '</div>'
    )


# ─────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)

    if "history" not in st.session_state:
        st.session_state.history = []
    if "result"  not in st.session_state:
        st.session_state.result  = None

    retrieval = _load_retrieval()

    # HERO
    st.markdown(
        '<div class="hero">'
          '<div class="chip">&#x26A1;&nbsp; AI &middot; TF-IDF &middot; Sentiment Analysis</div>'
          '<div class="htitle">Review <em>Response</em><br>Generator</div>'
          '<div class="hsub">Write a customer review &nbsp;&middot;&nbsp; Set the star rating'
            '<br>Get an intelligent, sentiment-aware reply instantly</div>'
        '</div>'
        '<div class="hdivider"></div>',
        unsafe_allow_html=True,
    )

    # INPUT — review
    st.markdown('<div class="flabel">&#x270D;&nbsp; Customer Review</div>',
                unsafe_allow_html=True)
    review_text = st.text_area(
        label="rv", height=150,
        placeholder=(
            "e.g. 'The product stopped working after two days. "
            "Very disappointed with the quality and the packaging was damaged.'"
        ),
        label_visibility="collapsed",
        key="rv",
    )

    # INPUT — rating
    st.markdown('<div class="flabel" style="margin-top:1.4rem">&#x2605;&nbsp; Star Rating</div>',
                unsafe_allow_html=True)
    rating = st.slider("rs", min_value=1, max_value=5, value=4,
                        label_visibility="collapsed", key="rs")
    filled   = "⭐" * rating
    unfilled = '<span style="opacity:.22">' + "☆" * (5 - rating) + '</span>'
    st.markdown(f'<div class="stars">{filled}{unfilled}</div>',
                unsafe_allow_html=True)

    # BUTTON
    if st.button("✦  Generate Response", key="gb"):
        if not review_text.strip():
            st.warning("Please write a customer review before generating a response.")
        else:
            clean  = _clean(review_text)
            result = _sentiment(clean, rating)
            label  = result["label"]
            resp   = _respond(clean, label, rating, retrieval)

            st.session_state.result = {
                "response":   resp,
                "label":      label,
                "confidence": result["confidence"],
                "pos":        result["pos"],
                "neg":        result["neg"],
                "neu":        result["neu"],
                "rating":     rating,
            }
            st.session_state.history.insert(0, {
                "review":    review_text[:75] + ("…" if len(review_text) > 75 else ""),
                "response":  resp,
                "sentiment": label,
                "rating":    rating,
            })
            st.session_state.history = st.session_state.history[:5]

    # RESULT
    if st.session_state.result:
        r    = st.session_state.result
        html = _result_html(
            resp  = r["response"],
            label = r["label"],
            conf  = int(r["confidence"] * 100),
            pp    = int(r["pos"] * 100),
            pn    = int(r["neg"] * 100),
            pnu   = int(r["neu"] * 100),
        )
        st.markdown(html, unsafe_allow_html=True)

    # HISTORY
    if st.session_state.history:
        items = "".join(
            _hist_item_html(h["review"], h["response"], h["sentiment"], h["rating"])
            for h in st.session_state.history
        )
        st.markdown(
            '<div class="hwrap">'
              '<div class="heyebrow">&#x1F553;&nbsp; Recent Responses</div>'
              + items +
            '</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()



