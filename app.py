import streamlit as st
import pandas as pd
import re
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
import PyPDF2

nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('punkt',     quiet=True)

st.set_page_config(page_title="Resume Screener", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.main-header{background:linear-gradient(135deg,#667eea,#764ba2);padding:2rem;border-radius:12px;margin-bottom:2rem;color:white;text-align:center}
.main-header h1{font-size:2.2rem;margin:0}
.main-header p{font-size:1rem;opacity:.9;margin-top:.5rem}
.metric-card{background:white;border:1px solid #e0e0e0;border-radius:10px;padding:1.2rem;text-align:center}
.metric-card .val{font-size:2rem;font-weight:700;color:#667eea}
.metric-card .lbl{font-size:.8rem;color:#888;text-transform:uppercase;letter-spacing:.5px}
.rank-card{background:white;border:1px solid #e8e8e8;border-radius:10px;padding:1rem 1.2rem;margin-bottom:.8rem}
.rank-card.top1{border-left:4px solid #FFD700}
.rank-card.top2{border-left:4px solid #C0C0C0}
.rank-card.top3{border-left:4px solid #CD7F32}
.rank-card.other{border-left:4px solid #667eea}
.badge-high{background:#d4edda;color:#155724;padding:2px 10px;border-radius:20px;font-size:12px;font-weight:600}
.badge-good{background:#cce5ff;color:#004085;padding:2px 10px;border-radius:20px;font-size:12px;font-weight:600}
.badge-partial{background:#fff3cd;color:#856404;padding:2px 10px;border-radius:20px;font-size:12px;font-weight:600}
.badge-low{background:#f8d7da;color:#721c24;padding:2px 10px;border-radius:20px;font-size:12px;font-weight:600}
.skill-match{background:#d4edda;color:#155724;padding:2px 8px;border-radius:12px;font-size:11px;margin:2px;display:inline-block}
.skill-miss{background:#f8d7da;color:#721c24;padding:2px 8px;border-radius:12px;font-size:11px;margin:2px;display:inline-block}
</style>
""", unsafe_allow_html=True)

ALL_SKILLS = [
    'python','sql','java','javascript','r','scala','matlab',
    'machine learning','deep learning','data analysis','data science',
    'natural language processing','nlp','computer vision','statistics',
    'artificial intelligence','neural network','regression','classification',
    'pandas','numpy','scikit-learn','tensorflow','pytorch','keras',
    'matplotlib','seaborn','scipy','nltk','spacy','xgboost',
    'mysql','postgresql','mongodb','sqlite','nosql',
    'tableau','power bi','excel','google analytics','looker',
    'aws','azure','gcp','docker','kubernetes','git','github',
    'communication','problem solving','teamwork','leadership',
    'project management','agile','scrum','data visualization',
    'feature engineering','flask','fastapi','streamlit',
]

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str): return ''
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split()
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

def extract_pdf_text(file_bytes):
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        return ' '.join(p.extract_text() or '' for p in reader.pages)
    except Exception:
        return ''

def extract_skills(text, skills):
    t = str(text).lower()
    return [s for s in skills if s.lower() in t]

def get_rec(score):
    if score >= 70: return 'Highly Recommended', 'badge-high'
    if score >= 50: return 'Good Match',          'badge-good'
    if score >= 30: return 'Partial Match',        'badge-partial'
    return 'Low Match', 'badge-low'

def rank_cls(rank):
    return {1:'top1',2:'top2',3:'top3'}.get(rank,'other')

def rank_emoji(rank):
    return {1:'🥇',2:'🥈',3:'🥉'}.get(rank, f'#{rank}')

with st.sidebar:
    st.markdown("## 🎯 Resume Screener")
    st.markdown("**AI-Powered Candidate Ranking**")
    st.divider()
    st.markdown("### 📂 Upload Resumes")
    uploaded = st.file_uploader("Upload PDF or TXT resumes",
                                 type=['pdf','txt'],
                                 accept_multiple_files=True)
    st.markdown("### 📋 Job Description")
    jd_input = st.text_area("Paste job description here", height=200,
                             placeholder="Paste the full job description...")
    st.markdown("### ⚙️ Settings")
    tw = st.slider("TF-IDF weight", 0.0, 1.0, 0.6, 0.1)
    sw = round(1.0 - tw, 1)
    st.caption(f"Skill match weight: {sw}")
    run = st.button("🚀 Analyze Candidates", use_container_width=True, type="primary")

st.markdown("""
<div class="main-header">
  <h1>🎯 AI Resume Screening System</h1>
  <p>Upload resumes · Paste a job description · Get explainable AI-powered candidate rankings instantly</p>
</div>
""", unsafe_allow_html=True)

if not uploaded or not jd_input.strip():
    c1,c2,c3 = st.columns(3)
    c1.info("**Step 1**\n\nUpload resume files (PDF or TXT) in the sidebar")
    c2.info("**Step 2**\n\nPaste the job description in the sidebar")
    c3.info("**Step 3**\n\nClick **Analyze Candidates** to get rankings")
    st.stop()

if run or 'results' in st.session_state:
    if run:
        results = []
        prog = st.progress(0, text="Processing resumes...")
        jd_clean   = clean_text(jd_input)
        req_skills = extract_skills(jd_clean, ALL_SKILLS)
        all_texts  = [jd_clean]
        names, raws = [], []

        for i, f in enumerate(uploaded):
            prog.progress((i+1)/len(uploaded), text=f"Reading {f.name}...")
            raw = f.read()
            txt = extract_pdf_text(raw) if f.name.endswith('.pdf') else raw.decode('utf-8', errors='ignore')
            cleaned = clean_text(txt)
            all_texts.append(cleaned)
            names.append(f.name.rsplit('.',1)[0])
            raws.append(cleaned)

        prog.progress(1.0, text="Scoring...")
        tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=1)
        mat   = tfidf.fit_transform(all_texts)
        sims  = cosine_similarity(mat[0], mat[1:])[0]

        for i, name in enumerate(names):
            res_skills = extract_skills(raws[i], ALL_SKILLS)
            matched    = list(set(res_skills) & set(req_skills))
            missing    = list(set(req_skills)  - set(res_skills))
            sp         = round(len(matched)/max(len(req_skills),1)*100, 1)
            ts         = round(sims[i]*100, 1)
            fs         = round(ts*tw + sp*sw, 1)
            rec, bcls  = get_rec(fs)
            results.append(dict(name=name, tfidf_score=ts, skill_match=sp,
                                final_score=fs, matched=matched, missing=missing,
                                recommendation=rec, badge_cls=bcls))

        results.sort(key=lambda x: x['final_score'], reverse=True)
        for i,r in enumerate(results): r['rank'] = i+1
        prog.empty()
        st.session_state['results']    = results
        st.session_state['req_skills'] = req_skills

    results    = st.session_state['results']
    req_skills = st.session_state['req_skills']
    top        = results[0]

    st.success(f"🏆 **Top Candidate:** {top['name']} — Score: **{top['final_score']}%** | Skills Matched: **{len(top['matched'])}/{len(req_skills)}**")

    c1,c2,c3,c4,c5 = st.columns(5)
    for col, val, lbl in [
        (c1, len(results), 'Candidates'),
        (c2, f"{top['final_score']}%", 'Top Score'),
        (c3, f"{round(sum(r['final_score'] for r in results)/len(results),1)}%", 'Avg Score'),
        (c4, len(req_skills), 'Skills Required'),
        (c5, sum(1 for r in results if r['final_score']>=70), 'Highly Recommended'),
    ]:
        col.markdown(f'<div class="metric-card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1,tab2,tab3,tab4 = st.tabs(["🏆 Leaderboard","📊 Analytics","🔍 Candidate Details","📥 Download Report"])

    with tab1:
        st.markdown("### Candidate Rankings")
        st.markdown("**Required skills:** " + " ".join([f'`{s}`' for s in req_skills]))
        st.divider()
        for r in results:
            mh = ' '.join([f'<span class="skill-match">{s}</span>' for s in r['matched']]) or '<i style="color:#aaa">none</i>'
            gh = ' '.join([f'<span class="skill-miss">{s}</span>'  for s in r['missing']]) or '<span style="color:green">All matched!</span>'
            st.markdown(f"""
            <div class="rank-card {rank_cls(r['rank'])}">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                <div style="font-size:1.1rem;font-weight:600">{rank_emoji(r['rank'])} &nbsp; {r['name']}</div>
                <span class="{r['badge_cls']}">{r['recommendation']}</span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-bottom:10px;font-size:13px">
                <div><b>Final score</b><br><span style="font-size:1.3rem;font-weight:700;color:#667eea">{r['final_score']}%</span></div>
                <div><b>TF-IDF</b><br><span style="font-size:1.1rem">{r['tfidf_score']}%</span></div>
                <div><b>Skill match</b><br><span style="font-size:1.1rem">{r['skill_match']}%</span></div>
              </div>
              <div style="font-size:12px;margin-bottom:4px"><b>Has:</b> {mh}</div>
              <div style="font-size:12px"><b>Missing:</b> {gh}</div>
            </div>""", unsafe_allow_html=True)

    with tab2:
        ca,cb = st.columns(2)
        with ca:
            st.markdown("#### Final score comparison")
            fig,ax = plt.subplots(figsize=(6,max(3,len(results)*0.5)))
            colors = ['#FFD700' if r['rank']==1 else '#C0C0C0' if r['rank']==2 else '#CD7F32' if r['rank']==3 else '#667eea' for r in results]
            ax.barh([r['name'][:18] for r in reversed(results)],[r['final_score'] for r in reversed(results)],color=list(reversed(colors)),height=0.5)
            ax.set_xlabel('Score (%)'); ax.set_xlim(0,100); ax.spines[['top','right']].set_visible(False)
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with cb:
            st.markdown("#### Recommendation breakdown")
            vals   = [sum(1 for r in results if r['final_score']>=70),sum(1 for r in results if 50<=r['final_score']<70),sum(1 for r in results if 30<=r['final_score']<50),sum(1 for r in results if r['final_score']<30)]
            labels = ['Highly Recommended','Good Match','Partial Match','Low Match']
            clrs   = ['#28a745','#007bff','#ffc107','#dc3545']
            nz     = [(l,v,c) for l,v,c in zip(labels,vals,clrs) if v>0]
            if nz:
                fig2,ax2 = plt.subplots(figsize=(5,3))
                ax2.pie([x[1] for x in nz],labels=[x[0] for x in nz],colors=[x[2] for x in nz],autopct='%1.0f%%',startangle=90,textprops={'fontsize':9})
                plt.tight_layout(); st.pyplot(fig2); plt.close()

        if len(results) > 1:
            st.markdown("#### Score breakdown — TF-IDF vs Skill match")
            fig3,ax3 = plt.subplots(figsize=(8,3))
            x = range(len(results)); w = 0.35
            ax3.bar([i-w/2 for i in x],[r['tfidf_score'] for r in results],w,label='TF-IDF',color='#667eea',alpha=0.8)
            ax3.bar([i+w/2 for i in x],[r['skill_match'] for r in results],w,label='Skill match',color='#28a745',alpha=0.8)
            ax3.set_xticks(list(x)); ax3.set_xticklabels([r['name'][:12] for r in results],rotation=30,ha='right',fontsize=9)
            ax3.set_ylabel('Score (%)'); ax3.set_ylim(0,100); ax3.legend(fontsize=9); ax3.spines[['top','right']].set_visible(False)
            plt.tight_layout(); st.pyplot(fig3); plt.close()

    with tab3:
        sel = st.selectbox("Select a candidate", [r['name'] for r in results])
        r   = next(x for x in results if x['name']==sel)
        cx,cy = st.columns([1,2])
        with cx:
            st.metric("Final score",  f"{r['final_score']}%")
            st.metric("TF-IDF score", f"{r['tfidf_score']}%")
            st.metric("Skill match",  f"{r['skill_match']}%")
            st.metric("Rank", f"{rank_emoji(r['rank'])} {r['rank']} of {len(results)}")
        with cy:
            st.markdown("**Matched skills:**")
            if r['matched']:
                st.markdown(' '.join([f'<span class="skill-match">{s}</span>' for s in r['matched']]),unsafe_allow_html=True)
            else:
                st.warning("No required skills detected.")
            st.markdown("<br>**Missing skills:**",unsafe_allow_html=True)
            if r['missing']:
                st.markdown(' '.join([f'<span class="skill-miss">{s}</span>' for s in r['missing']]),unsafe_allow_html=True)
                st.info(f"💡 Candidate should upskill in: {', '.join(r['missing'])}")
            else:
                st.success("All required skills present!")

    with tab4:
        df_out = pd.DataFrame([{
            'Rank':r['rank'],'Candidate':r['name'],
            'Final Score (%)':r['final_score'],'TF-IDF Score':r['tfidf_score'],
            'Skill Match (%)':r['skill_match'],'Matched Skills':', '.join(r['matched']),
            'Missing Skills':', '.join(r['missing']),'Recommendation':r['recommendation'],
        } for r in results])
        st.dataframe(df_out, use_container_width=True)
        st.download_button("📥 Download CSV report",
                           df_out.to_csv(index=False).encode('utf-8'),
                           "resume_screening_report.csv","text/csv",
                           use_container_width=True)