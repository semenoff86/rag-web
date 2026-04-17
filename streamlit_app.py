from __future__ import annotations

import base64
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st


API_BASE = os.getenv("RAG_API_BASE", "http://localhost:8000").rstrip("/")


def make_basic_headers(username: str, password: str) -> Dict[str, str]:
    raw = f"{username}:{password}".encode("utf-8")
    b64 = base64.b64encode(raw).decode("ascii")
    return {"Accept": "application/json", "Authorization": f"Basic {b64}"}


def api_headers() -> Dict[str, str]:
    headers: Dict[str, str] = {"Accept": "application/json"}
    if st.session_state.get("authenticated"):
        user = st.session_state.get("auth_user")
        password = st.session_state.get("auth_pass")
        if user is not None and password is not None:
            headers.update(make_basic_headers(str(user), str(password)))
    return headers


def api_get(path: str) -> Any:
    r = requests.get(f"{API_BASE}{path}", headers=api_headers(), timeout=60)
    r.raise_for_status()
    return r.json()


def api_put(path: str, payload: Dict[str, Any]) -> Any:
    r = requests.put(f"{API_BASE}{path}", json=payload, headers=api_headers(), timeout=60)
    r.raise_for_status()
    return r.json()


def api_post_upload_single(file_tuple: Tuple[str, bytes, str]) -> List[Dict[str, Any]]:
    filename, content, content_type = file_tuple
    files = {"files": (filename, content, content_type)}
    r = requests.post(f"{API_BASE}/upload", files=files, headers=api_headers(), timeout=600)
    r.raise_for_status()
    return r.json()


def api_post_ask(question: str, session_id: Optional[str]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"question": question}
    if session_id:
        payload["session_id"] = session_id
    r = requests.post(f"{API_BASE}/ask", json=payload, headers=api_headers(), timeout=600)
    r.raise_for_status()
    return r.json()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root{
          --bg-gradient: linear-gradient(135deg, #0b1220 0%, #111827 45%, #0f172a 100%);
          --card: rgba(17, 24, 39, 0.62);
          --card-border: rgba(148, 163, 184, 0.25);
          --accent: #38bdf8;
          --accent-2: #a78bfa;
          --text: #e5e7eb;
          --muted: rgba(229,231,235,0.72);
          --user-bg: rgba(20, 83, 70, 0.65);
          --assistant-bg: rgba(31, 41, 55, 0.85);
        }

        .stApp { background: transparent; color: var(--text); }
        .rag-root { background: var(--bg-gradient); min-height: 100vh; padding: 14px 10px 0; }

        .glass {
          backdrop-filter: blur(18px);
          -webkit-backdrop-filter: blur(18px);
          background: var(--card);
          border: 1px solid var(--card-border);
          border-radius: 18px;
          box-shadow: 0 18px 45px rgba(0,0,0,0.35);
        }

        .titlebar {
          display:flex; align-items:center; justify-content:space-between;
          padding: 14px 16px;
          margin-bottom: 12px;
        }

        .btn-glass button {
          background: rgba(15,23,42,0.45) !important;
          border: 1px solid rgba(148,163,184,0.25) !important;
          transition: transform 0.12s ease, border-color 0.12s ease !important;
        }
        .btn-glass button:hover { transform: translateY(-1px); border-color: var(--accent-2) !important; }

        .chat-scroll { max-height: 72vh; overflow-y: auto; padding: 6px 8px; }

        .msg {
          padding: 12px 14px;
          border-radius: 16px;
          margin: 10px 0;
          animation: fadeInUp 0.18s ease-out;
          border: 1px solid rgba(148,163,184,0.18);
        }
        .msg-user { background: var(--user-bg); margin-left: auto; max-width: 86%; }
        .msg-assistant { background: var(--assistant-bg); margin-right: auto; max-width: 90%; }

        .msg-meta {
          font-size: 0.72rem;
          opacity: 0.75;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          margin-bottom: 6px;
        }
        .typing {
          display:flex; gap:8px; align-items:center;
        }
        .dot {
          width: 7px; height: 7px; border-radius: 999px;
          background: var(--accent);
          animation: bounce 0.9s infinite ease-in-out;
        }
        .dot:nth-child(2) { animation-delay: 0.1s; }
        .dot:nth-child(3) { animation-delay: 0.2s; }
        @keyframes bounce {
          0%, 80%, 100% { transform: translateY(0); opacity: 0.55; }
          40% { transform: translateY(-4px); opacity: 1; }
        }
        @keyframes fadeInUp{
          from{ opacity:0; transform: translateY(6px); }
          to{ opacity:1; transform: translateY(0); }
        }

        .drop-zone {
          border-radius: 16px;
          border: 1px dashed rgba(148, 163, 184, 0.65);
          background: rgba(2,6,23,0.25);
          padding: 14px 14px;
        }

        .history-item {
          padding: 10px 12px;
          border-radius: 14px;
          margin-bottom: 8px;
          cursor: pointer;
          border: 1px solid rgba(148,163,184,0.18);
          background: rgba(2,6,23,0.18);
          transition: transform 0.12s ease, border-color 0.12s ease, background 0.12s ease;
        }
        .history-item:hover {
          transform: translateY(-1px);
          border-color: var(--accent);
          background: rgba(2,6,23,0.55);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def pretty_time(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def main() -> None:
    st.set_page_config(
        page_title="RAG Web Assistant",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "auth_user" not in st.session_state:
        st.session_state.auth_user = None
    if "auth_pass" not in st.session_state:
        st.session_state.auth_pass = None

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "config" not in st.session_state:
        st.session_state.config = None

    if not st.session_state.authenticated:
        st.markdown('<div class="rag-root">', unsafe_allow_html=True)
        st.markdown('<div class="glass" style="max-width:520px;margin:0 auto;padding:18px;">', unsafe_allow_html=True)
        st.markdown("### Вход в RAG Web Assistant")

        with st.form("login-form"):
            login = st.text_input("Логин", value="", placeholder="admin1604")
            password = st.text_input("Пароль", value="", type="password", placeholder="admin1604")
            submitted = st.form_submit_button("Войти", use_container_width=True)

        if submitted:
            try:
                login_clean = login.strip()
                password_clean = password.strip()
                r = requests.get(
                    f"{API_BASE}/config",
                    auth=(login_clean, password_clean),
                    timeout=60,
                )
                if r.status_code == 200:
                    st.session_state.authenticated = True
                    st.session_state.auth_user = login_clean
                    st.session_state.auth_pass = password_clean
                    st.session_state.config = r.json()
                    st.success("Авторизация успешна")
                    st.rerun()
                else:
                    st.error(f"Ошибка входа: backend вернул {r.status_code}. Проверь логин/пароль.")
            except Exception as e:
                st.error(f"Ошибка авторизации: {e}")

        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.stop()

    st.markdown('<div class="rag-root">', unsafe_allow_html=True)

    # --- Sidebar ---
    with st.sidebar:
        st.markdown('<div class="glass" style="padding:14px 14px; margin-bottom:12px;">', unsafe_allow_html=True)
        st.markdown("### ⚙️ Настройки RAG")

        cfg = st.session_state.config or {}
        chunk_size = st.slider("chunk_size", 100, 2000, int(cfg.get("chunk_size", 500)), step=50)
        chunk_overlap = st.slider("chunk_overlap", 0, 500, int(cfg.get("chunk_overlap", 50)), step=10)
        top_k = st.slider("top_k", 1, 10, int(cfg.get("top_k", 5)))
        temperature = st.slider("temperature", 0.0, 1.0, float(cfg.get("temperature", 0.2)), step=0.05)
        similarity_threshold = st.slider(
            "similarity_threshold", 0.0, 1.0, float(cfg.get("similarity_threshold", 0.3)), step=0.05
        )
        use_reranking = st.checkbox("use_reranking", bool(cfg.get("use_reranking", False)))

        system_prompt = st.text_area("system_prompt", value=str(cfg.get("system_prompt", "")), height=120)

        llm_provider = st.selectbox(
            "LLM Provider",
            ["openai_compatible", "ollama", "llama_cpp"],
            index=["openai_compatible", "ollama", "llama_cpp"].index(
                str(cfg.get("llm_provider", "openai_compatible"))
            ),
        )
        llm_model = st.text_input("LLM model", value=str(cfg.get("llm_model", "gpt-3.5-turbo")))
        embedding_model = st.text_input(
            "Embedding model",
            value=str(cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")),
        )

        if st.button("💾 Сохранить настройки", use_container_width=True):
            payload = {
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "top_k": top_k,
                "temperature": temperature,
                "system_prompt": system_prompt,
                "use_reranking": use_reranking,
                "similarity_threshold": similarity_threshold,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "embedding_model": embedding_model,
                # embedding_provider оставляем auto (стабильный фоллбек)
            }
            updated = api_put("/config", payload)
            st.session_state.config = updated
            st.success("Настройки сохранены")

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass drop-zone" style="margin-bottom:12px;">', unsafe_allow_html=True)
        st.markdown("### 📄 Загрузка документов")
        uploaded_files = st.file_uploader(
            "Перетащи файлы сюда (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("📚 Индексировать", use_container_width=True):
            total = len(uploaded_files)
            progress = st.progress(0)
            results: List[Dict[str, Any]] = []
            for idx, uf in enumerate(uploaded_files, start=1):
                file_bytes = uf.read()
                content_type = uf.type or "application/octet-stream"
                try:
                    resp = api_post_upload_single((uf.name, file_bytes, content_type))
                    results.extend(resp)
                    st.caption(f"✓ {uf.name} проиндексирован")
                except Exception as e:
                    st.error(f"Ошибка индексации {uf.name}: {e}")
                    results.append({"file_name": uf.name, "status": "error", "preview": "", "error_message": str(e)})
                progress.progress(idx / total)

            for item in results:
                if item.get("status") == "indexed":
                    preview = (item.get("preview") or "")[:500].replace("\n", " ")
                    st.info(f"{item['file_name']}: {preview}...")
            st.success("Индексация завершена")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass" style="padding:14px 14px; margin-bottom:12px;">', unsafe_allow_html=True)
        st.markdown("### 🕒 История диалогов")
        try:
            history = api_get("/history")
            # Упростим: отображаем только последние 8 сессий.
            for h in history[:8]:
                created = h["created_at"]
                dt = datetime.fromisoformat(created) if isinstance(created, str) else created
                last_q = h.get("last_question") or ""
                label = last_q[:70] + ("..." if len(last_q) > 70 else "")
                btn_key = f"sess_{h['session_id']}"
                if st.button(f"{pretty_time(dt)}\n{label}", key=btn_key, use_container_width=True):
                    st.session_state.session_id = h["session_id"]
                    st.session_state.messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in h.get("messages", [])
                    ]
        except Exception:
            st.caption("Не удалось загрузить историю")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass" style="padding:14px 14px;">', unsafe_allow_html=True)
        st.markdown("### 📦 KB Export/Import")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("⬇️ Экспорт KB", use_container_width=True):
                r = requests.get(f"{API_BASE}/export", headers=api_headers(), timeout=120)
                r.raise_for_status()
                url = r.json()["download_url"]
                st.info(f"Скачай: `{API_BASE}{url}`")
        with col2:
            imp = st.file_uploader("zip", type=["zip"], accept_multiple_files=False)
            if imp is not None and st.button("⬆️ Импорт", use_container_width=True):
                r = requests.post(
                    f"{API_BASE}/import",
                    files={"file": (imp.name, imp.read(), "application/zip")},
                    headers=api_headers(),
                    timeout=600,
                )
                r.raise_for_status()
                st.success("Импорт завершен")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- Main content ---
    col_left, col_right = st.columns([8, 2])

    with col_left:
        st.markdown('<div class="glass titlebar">', unsafe_allow_html=True)
        st.markdown(
            """
            <div>
              <div style="font-size:1.1rem; font-weight:700;">RAG Assistant</div>
              <div style="font-size:0.85rem; color: rgba(229,231,235,0.72);">FastAPI + Streamlit</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            if not st.session_state.messages:
                st.markdown(
                    """
                    <div class="glass" style="padding:18px 16px; margin: 2px 0 10px;">
                      <div style="font-size:1rem; font-weight:600; margin-bottom:8px;">Чат пока пуст</div>
                      <div style="font-size:0.92rem; opacity:0.82; line-height:1.55;">
                        1) Открой левую боковую панель и загрузи документы (PDF/TXT/MD).<br/>
                        2) При необходимости настрой параметры RAG.<br/>
                        3) Введи вопрос в поле ниже и нажми «Отправить».
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div class="chat-scroll">', unsafe_allow_html=True)
                for msg in st.session_state.messages:
                    role = msg["role"]
                    content = msg["content"]
                    if role == "user":
                        bubble = "msg msg-user"
                        meta = "Вы"
                        icon = "👤"
                    else:
                        bubble = "msg msg-assistant"
                        meta = "Ассистент"
                        icon = "🤖"
                    st.markdown(
                        f"""
                        <div class="{bubble}">
                          <div class="msg-meta">{icon} {meta}</div>
                          <div style="white-space:pre-wrap; font-size:0.95rem; line-height:1.5;">
                            {content}
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<hr style='opacity:0.15'/>", unsafe_allow_html=True)

        with st.form("chat-form", clear_on_submit=True):
            question = st.text_area(
                "Вопрос",
                placeholder="Спроси что-нибудь по загруженным документам...",
                label_visibility="collapsed",
            )
            c1, c2 = st.columns([4, 1])
            with c1:
                send = st.form_submit_button("Отправить", use_container_width=True)
            with c2:
                clear = st.form_submit_button("Очистить", use_container_width=True)

        if clear:
            st.session_state.messages = []
            st.session_state.session_id = None
            st.rerun()

        if send and question.strip():
            st.session_state.messages.append({"role": "user", "content": question.strip()})

            placeholder = st.empty()
            placeholder.markdown(
                """
                <div class="msg msg-assistant">
                  <div class="msg-meta">🤖 Ассистент</div>
                  <div class="typing">
                    <div class="dot"></div><div class="dot"></div><div class="dot"></div>
                    <div style="margin-left:10px; color: rgba(229,231,235,0.8);">печатает...</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            try:
                resp = api_post_ask(question.strip(), st.session_state.session_id)
                st.session_state.session_id = resp["session_id"]
                answer = resp["answer"]
                sources = resp.get("sources") or []
                latency = resp.get("latency_ms") or 0

                footer = ""
                if sources:
                    footer += "\n\nИсточники: " + ", ".join(sources)
                footer += f"\n\nLatency: {latency} ms"

                placeholder.empty()
                st.session_state.messages.append({"role": "assistant", "content": answer + footer})
                st.rerun()
            except Exception as e:
                placeholder.empty()
                st.session_state.messages.append({"role": "assistant", "content": f"Ошибка: {e}"})
                st.rerun()

    with col_right:
        st.markdown('<div class="glass" style="padding:14px 14px;">', unsafe_allow_html=True)
        st.markdown("### Подсказки")
        st.markdown("- Загрузите документы в правой панели.\n- Настройте `chunk_size`, `top_k`, `temperature`.\n- Задайте вопрос в чате.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

