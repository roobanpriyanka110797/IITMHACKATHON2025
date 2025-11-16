from flask import Flask, request, jsonify,render_template
import os, io, json
import requests
import pdfplumber
import numpy as np
import faiss
from openai import AzureOpenAI, OpenAIError
import urllib3

# Disable HTTPS warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# =======================================================
#                 FLASK APP INITIALIZE
# =======================================================
app = Flask(__name__)

DATA_DIR = "./data"
CPWD_DIR = os.path.join(DATA_DIR, "cpwd")
IRS_DIR = os.path.join(DATA_DIR, "irs")

os.makedirs(CPWD_DIR, exist_ok=True)
os.makedirs(IRS_DIR, exist_ok=True)
# =======================================================
#                 AZURE CONFIG (REQUIRED)
# =======================================================
AZURE_API_KEY = 'key'
AZURE_ENDPOINT = 'url'

CHAT_DEPLOYMENT = 'gpt-4o-mini'
EMBED_DEPLOYMENT = 'text-embedding-3-small'

CHAT_API_VERSION = "2024-02-01"
EMBED_API_VERSION = "2024-02-01"

chat_client = AzureOpenAI(
    api_key=AZURE_API_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version=CHAT_API_VERSION
)

embed_client = AzureOpenAI(
    api_key=AZURE_API_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version=EMBED_API_VERSION
)

# =======================================================
#              FILE LOCATIONS / CONFIG
# =======================================================
INDEX_DIR = "./rag_index"
os.makedirs(INDEX_DIR, exist_ok=True)

FAISS_INDEX = os.path.join(INDEX_DIR, "faiss.index")
META_FILE = os.path.join(INDEX_DIR, "metadata.jsonl")

CPWD_URLS_FILE = "cpwd_urls.txt"
IRS_URLS_FILE = "irs_urls.txt"

# embedding dim for text-embedding-3-small is 1536
VECTOR_DIM = 1536

# =======================================================
#                PDF TEXT EXTRACTION
# =======================================================
def extract_pdf_text(fileobj):
    try:
        with pdfplumber.open(fileobj) as pdf:
            return "\n".join([(p.extract_text() or "") for p in pdf.pages])
    except Exception as e:
        print("[ERROR] extract_pdf_text:", e)
        return ""

def extract_pdf_bytes(data):
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join([(p.extract_text() or "") for p in pdf.pages])
    except Exception as e:
        print("[ERROR] extract_pdf_bytes:", e)
        return ""

# =======================================================
#                CLEAN PDF TEXT
# =======================================================
def clean_text(text):
    cleaned = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # skip "Page X" lines sometimes
        if line.lower().startswith("page "):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)

# =======================================================
#                AZURE EMBEDDINGS
# =======================================================
def embed_texts(texts):
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return []
    try:
        resp = embed_client.embeddings.create(
            model=EMBED_DEPLOYMENT,
            input=texts
        )
        return [d.embedding for d in resp.data]
    except Exception as e:
        print("[ERROR] embed_texts:", e)
        return []

def embed_query(query):
    if not query or not query.strip():
        raise ValueError("Query is empty")
    try:
        resp = embed_client.embeddings.create(
            model=EMBED_DEPLOYMENT,
            input=query
        )
        return resp.data[0].embedding
    except Exception as e:
        print("[ERROR] embed_query:", e)
        raise

# =======================================================
#                CHUNKING
# =======================================================
def chunk(text, size=1000, overlap=150):
    if not text:
        return []
    res, start = [], 0
    L = len(text)
    while start < L:
        end = start + size
        res.append(text[start:end])
        start = end - overlap
    return res

# =======================================================
#            FAISS INDEX BUILD / SAVE / LOAD / APPEND
# =======================================================
def build_index(vectors):
    if not vectors:
        dim = VECTOR_DIM
    else:
        dim = len(vectors[0])
    idx = faiss.IndexFlatL2(dim)
    idx.add(np.array(vectors, dtype=np.float32))
    return idx

def save_index(idx, metas):
    # write index
    faiss.write_index(idx, FAISS_INDEX)
    # write metadata lines
    with open(META_FILE, "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

def load_index():
    if not os.path.exists(FAISS_INDEX) or not os.path.exists(META_FILE):
        return None, []
    try:
        idx = faiss.read_index(FAISS_INDEX)
        metas = [json.loads(l) for l in open(META_FILE, "r", encoding="utf-8")]
        return idx, metas
    except Exception as e:
        print("[ERROR] load_index:", e)
        return None, []

def append_vectors_to_index(new_vectors, new_metas):
    """
    Load existing index and metadata, append new vectors and metas, and save back.
    """
    if not new_vectors:
        return 0

    idx, metas = load_index()
    if idx is None:
        # No existing index — build new
        idx = build_index(new_vectors)
        metas = new_metas.copy()
    else:
        # Validate dims
        if idx.d != len(new_vectors[0]):
            raise ValueError(f"Dimension mismatch: index dim {idx.d} vs new vector dim {len(new_vectors[0])}")
        # add vectors
        idx.add(np.array(new_vectors, dtype=np.float32))
        metas.extend(new_metas)

    save_index(idx, metas)
    return len(new_vectors)

# =======================================================
#            BASIC CPWD/IRS URL LOADING HELPERS
# =======================================================
def load_urls(path):
    if not os.path.exists(path):
        print(f"[WARN] URL file missing: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

# =======================================================
#    INGEST CPWD + IRS (ONE-TIME) and uploaded files (append)
# =======================================================
def ingest_base_cpwd_irs():
    """
    Build the base index from CPWD and IRS URLs if not already present.
    Only runs when no FAISS index exists.
    """
    if os.path.exists(FAISS_INDEX) and os.path.exists(META_FILE):
        print("[INFO] Base index already exists. Skipping CPWD/IRS ingest.")
        return 0

    vectors, metas = [], []

    def ingest_remote_pdf(url, source_tag):
        """
        Download a CPWD/IRS PDF once and store under ./data folder.
        Reuse local file if already downloaded.
        """
        try:
            # Determine correct folder
            folder = CPWD_DIR if source_tag == "cpwd" else IRS_DIR

            # Create filename from URL
            pdf_name = url.split("/")[-1]
            local_path = os.path.join(folder, pdf_name)

            # ------------------------------------------
            # 1️⃣ If PDF already downloaded → reuse it
            # ------------------------------------------
            if os.path.exists(local_path):
                print(f"[INFO] Using cached {source_tag.upper()} PDF: {local_path}")
                with open(local_path, "rb") as f:
                    pdf_bytes = f.read()
            else:
                # ------------------------------------------
                # 2️⃣ Download and save PDF locally
                # ------------------------------------------
                print(f"[INFO] Downloading {source_tag.upper()} PDF: {url}")
                r = requests.get(url, timeout=30)
                if r.status_code != 200:
                    print(f"[WARN] Failed to download {url}: {r.status_code}")
                    return 0

                pdf_bytes = r.content

                # Save file
                with open(local_path, "wb") as f:
                    f.write(pdf_bytes)

                print(f"[INFO] Saved PDF to {local_path}")

            # ------------------------------------------
            # Extract + embed
            # ------------------------------------------
            txt = extract_pdf_bytes(pdf_bytes)
            txt = clean_text(txt)

            if not txt.strip():
                print(f"[WARN] Empty text in {local_path}")
                return 0

            chunks = chunk(txt)
            embeddings = embed_texts(chunks)
            if not embeddings:
                print(f"[WARN] No embeddings for {local_path}")
                return 0

            count = 0
            for ch, emb in zip(chunks, embeddings):
                metas.append({
                    "text": ch,
                    "source": source_tag,
                    "url": url,
                    "local_file": local_path
                })
                vectors.append(emb)
                count += 1

            return count

        except Exception as e:
            print(f"[ERROR] ingest_remote_pdf({url}): {e}")
            return 0


def append_uploaded_files(files):
    """
    Embed uploaded files and append to existing index (or create index if missing).
    Returns number of new vectors added.
    """
    new_vectors, new_metas = [], []
    for f in files:
        txt = extract_pdf_text(f)
        txt = clean_text(txt)
        if not txt.strip():
            print(f"[WARN] Uploaded PDF {getattr(f, 'filename', 'unknown')} produced no text.")
            continue
        chunks = chunk(txt)
        embeddings = embed_texts(chunks)
        if not embeddings:
            print(f"[WARN] No embeddings for uploaded file {getattr(f, 'filename', 'unknown')}")
            continue
        for ch, emb in zip(chunks, embeddings):
            new_metas.append({"text": ch, "source": "uploaded", "filename": getattr(f, "filename", None)})
            new_vectors.append(emb)

    if not new_vectors:
        return 0

    added = append_vectors_to_index(new_vectors, new_metas)
    print(f"[INFO] Appended {added} vectors from uploaded files.")
    return added

# =======================================================
#              RAG SEARCH
# =======================================================
def rag_search(query, top_k=8):
    idx, metas = load_index()
    if not idx:
        return []
    emb = embed_query(query)
    scores, ids = idx.search(np.array(emb, dtype=np.float32).reshape(1, -1), top_k)
    results = []
    for i in ids[0]:
        if i < len(metas):
            results.append(metas[i])
    return results

# =======================================================
#    STAGE 1: GPT EXTRACT INTERVENTIONS (Robust JSON)
# =======================================================
def extract_interventions(text):
    CLEAN = clean_text(text)
    prompt = f"""
Extract road safety interventions into STRICT JSON ONLY.

JSON Format:
{{
  "A": [], "B": [], "C": [], "D": [], "E": [], "F": []
}}

Each entry inside arrays must be:
{{
  "id": "",
  "category": "",
  "index": 0,
  "location": "",
  "intervention_1": "",
  "intervention_2": ""
}}

RULES:
- NO explanations
- NO text outside JSON
- NO comments
- NO markdown
- If unsure, leave arrays empty.
- NEVER change key names.

TEXT:
{CLEAN}
"""
    try:
        resp = chat_client.chat.completions.create(
            model=CHAT_DEPLOYMENT,
            temperature=0,
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = resp.choices[0].message.content.strip()
    except Exception as e:
        print("[ERROR] extract_interventions chat call:", e)
        return {"A": [], "B": [], "C": [], "D": [], "E": [], "F": []}

    try:
        return json.loads(raw)
    except:
        fixed = raw.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(fixed)
        except Exception as e:
            print("[ERROR] Failed to parse interventions JSON:", e)
            return {"A": [], "B": [], "C": [], "D": [], "E": [], "F": []}

# =======================================================
#    STAGE 2: GPT COST PREDICTOR USING RAG CONTEXT
# =======================================================
def predict_quantity(intervention):
    hits = rag_search(intervention, top_k=20)
    context = "\n\n".join([h.get("text", "") for h in hits])

    prompt = f"""
You are an expert CPWD/IRS estimator. Using ONLY the text from CONTEXT, perform these steps:

1. Identify the best matching CPWD or IRS item(s).  
2. Extract item code EXACTLY as written in context.  
3. Extract description and unit EXACTLY as written in context.  
4. Extract rate (if available) EXACTLY as written.  
5. Estimate quantity required for the intervention using engineering reasoning.  
6. Compute total cost = quantity * rate (if both exist).  
7. Give a confidence score (high/medium/low).  
8. Provide STRICT JSON ONLY.

INTERVENTION:
{intervention}

CONTEXT:
{context}

STRICT JSON FORMAT TO RETURN:
{{
  "predictions": [
    {{
      "item_code": "",
      "item_match_confidence": "",
      "material_name": "",
      "description": "",
      "unit": "",
      "quantity_estimation_method": "",
      "estimated_quantity": "",
      "dsr_rate": "",
      "total_cost_estimate": "",
      "source": "",
      "reference": ""
    }}
  ]
}}

RULES:
- NEVER create item codes or rates not found in CONTEXT.
- If no item matches → return an empty list.
- If unsure → set item_match_confidence to "low".
- Use EXACT wording from the context for description, unit, and rate.
- Estimated quantity must be realistic (e.g., "1 nos", "2 sqm", "5 m").
- NEVER include explanations outside JSON.
"""
    try:
        resp = chat_client.chat.completions.create(
            model=CHAT_DEPLOYMENT,
            temperature=0,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = resp.choices[0].message.content.strip()
    except Exception as e:
        print("[ERROR] predict_quantity chat call:", e)
        return {"predictions": [], "error": str(e)}

    try:
        return json.loads(raw)
    except:
        fixed = raw.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(fixed)
        except Exception as e:
            print("[ERROR] Failed to parse prediction JSON:", e)
            return {"predictions": []}

# =======================================================
#                   MAIN ROUTE
# =======================================================
@app.route("/", methods=["GET", "POST"])
def main():
    if request.method == "GET":
        return render_template("index.html")

    # Correct input name for your HTML form
    files = request.files.getlist("file")
    if not files:
        return render_template("index.html", error="Please upload a PDF.")

    # Ensure base CPWD/IRS index exists (one-time)
    ingest_base_cpwd_irs()

    # Stage 1: Extract full text from uploaded PDFs
    full_text = ""
    for f in files:
        full_text += extract_pdf_text(f) + "\n"

    interventions_json = extract_interventions(full_text)

    # Flatten interventions
    interventions = []
    for cat, rows in interventions_json.items():
        for r in rows:
            if r.get("intervention_1"):
                interventions.append(r["intervention_1"])
            if r.get("intervention_2"):
                interventions.append(r["intervention_2"])

    # Append uploaded PDFs to FAISS index
    append_uploaded_files(files)

    # Stage 2: Predict using RAG
    results = []
    for inv in interventions:
        results.append({
            "intervention": inv,
            "prediction": predict_quantity(inv)
        })

    # Convert to HTML table
    table_html = generate_html_table(results)

    # Render page with results table
    return render_template("index.html", table_data=table_html)

# =======================================================
# HTML Table
# =======================================================
def generate_html_table(results):
    html = """
    <table class="result-table">
        <tr>
            <th>Intervention</th>
            <th>Prediction Details</th>
        </tr>
    """

    for row in results:
        html += f"""
        <tr>
            <td>{row['intervention']}</td>
            <td><pre>{json.dumps(row['prediction'], indent=2)}</pre></td>
        </tr>
        """
    html += "</table>"
    return html



# =======================================================
# RUN
# =======================================================
if __name__ == "__main__":
    app.run(debug=True)
