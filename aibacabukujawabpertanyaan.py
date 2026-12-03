import gc
import os
import re
import tempfile
import numpy as np
import faiss
import streamlit as st
from pypdf import PdfReader
import docx2txt
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ==============================================================================
# KONFIGURASI HALAMAN WEB (STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="AI Document Q&A (Transformer RAG)",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)")
st.markdown("""
**Irwan Abdullah,261012000078,S2 Teknik Informatika UNPAM | Modul Praktikum Kecerdasan Buatan**  
Sistem ini menggunakan arsitektur **Transformer Encoder** (*MiniLM*) untuk pencarian semantik 
dan **Transformer Encoder-Decoder** (*Flan-T5*) untuk generasi jawaban berdasarkan dokumen.
""")

# ==============================================================================
# FUNGSI PEMUATAN MODEL TRANSFORMER (OPTIMASI HEMAT RAM)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model Transformer Encoder...")
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

@st.cache_resource(show_spinner="Memuat model Transformer Generator (Flan-T5)...")
def load_llm_model():
    model_id = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        low_cpu_mem_usage=True
    )
    return tokenizer, model

# ==============================================================================
# FUNGSI EKSTRAKSI TEKS & CHUNKING MANDIRI (TANPA LANGCHAIN)
# ==============================================================================
def split_text_chunks(text, chunk_size=450, overlap=80):
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def process_uploaded_files(uploaded_files):
    all_chunks = []

    for uploaded_file in uploaded_files:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            raw_text = ""
            if file_extension == ".pdf":
                reader = PdfReader(tmp_file_path)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        raw_text += extracted + "\n"
            elif file_extension == ".docx":
                raw_text = docx2txt.process(tmp_file_path) or ""
            elif file_extension == ".txt":
                with open(tmp_file_path, "r", encoding="utf-8", errors="ignore") as f:
                    raw_text = f.read()
            else:
                st.warning(f"Format file {uploaded_file.name} tidak didukung.")
                continue

            text_chunks = split_text_chunks(raw_text)
            for chunk in text_chunks:
                all_chunks.append({
                    "content": chunk,
                    "source": uploaded_file.name
                })

        except Exception as e:
            st.error(f"Gagal membaca file {uploaded_file.name}: {e}")
        finally:
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

    return all_chunks

# ==============================================================================
# ANTARMUKA PENGGUNA (SIDEBAR & MAIN AREA)
# ==============================================================================
with st.sidebar:
    st.header("1. Unggah Data Referensi")
    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    process_btn = st.button("Proses & Latih Pengetahuan AI", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### Parameter Teknis")
    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)",
        min_value=1, max_value=4, value=2,
        help="Jumlah paragraf paling relevan yang diambil dari Vector DB."
    )

    if st.button("Reset Riwayat Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# Inisialisasi Session State
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "doc_chunks" not in st.session_state:
    st.session_state.doc_chunks = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Proses saat tombol ditekan
if process_btn:
    if not uploaded_files:
        st.sidebar.error("Silakan unggah minimal satu dokumen terlebih dahulu.")
    else:
        with st.spinner("Membaca dokumen, membuat chunks, dan menghitung vektor embedding..."):
            chunks = process_uploaded_files(uploaded_files)
            if not chunks:
                st.sidebar.error("Tidak ada teks yang berhasil diekstrak dari dokumen.")
            else:
                embed_model = load_embedding_model()
                texts = [item["content"] for item in chunks]
                embeddings = embed_model.encode(texts, convert_to_numpy=True).astype("float32")

                dimension = embeddings.shape[1]
                index = faiss.IndexFlatL2(dimension)
                index.add(embeddings)

                st.session_state.faiss_index = index
                st.session_state.doc_chunks = chunks
                gc.collect()
                st.sidebar.success(
                    f"Berhasil memproses {len(chunks)} potongan teks dari {len(uploaded_files)} dokumen!"
                )

# Area Utama: Tanya Jawab
st.header("2. Ajukan Pertanyaan ke Dokumen")

if st.session_state.faiss_index is None:
    st.info("Silakan unggah dokumen (PDF/Word/TXT) dan klik **'Proses & Latih Pengetahuan AI'** pada panel sebelah kiri untuk memulai.")
else:
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if "sources" in chat:
                with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                    for idx, src in enumerate(chat["sources"]):
                        st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src['source']}`):")
                        st.caption(src["content"])

    user_question = st.chat_input("Tanyakan sesuatu berdasarkan isi dokumen Anda...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Mencari konteks relevan & menyusun jawaban..."):
                embed_model = load_embedding_model()
                query_vector = embed_model.encode([user_question], convert_to_numpy=True).astype("float32")

                k = min(top_k, len(st.session_state.doc_chunks))
                _, indices = st.session_state.faiss_index.search(query_vector, k)
                retrieved_docs = [st.session_state.doc_chunks[i] for i in indices[0]]

                context_text = "\n\n".join([doc["content"] for doc in retrieved_docs])

                tokenizer, llm_model = load_llm_model()
                prompt = (
                    f"Answer the question based strictly on the context below. "
                    f"If the answer is not in the context, say 'Informasi tidak ditemukan di dokumen.'\n\n"
                    f"Context:\n{context_text}\n\n"
                    f"Question: {user_question}\nAnswer:"
                )

                inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
                outputs = llm_model.generate(
                    **inputs,
                    max_new_tokens=200,
                    temperature=0.2,
                    do_sample=True
                )
                answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

                st.markdown(answer)

                with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                    for idx, src in enumerate(retrieved_docs):
                        st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src['source']}`):")
                        st.caption(src["content"])

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved_docs
                })
                gc.collect()
