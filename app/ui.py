"""Streamlit entry point. Run with python -m streamlit run app/ui.py."""

from math import ceil

import httpx
import streamlit as st

from app.models import Answer, Filters, Question, UploadResult
from app.ui_client import DocumentAPI, RequestFailed, UISettings

SAMPLE = (
    b"Revenue grew 8% in Q2 to $2.4 million. Operating costs fell 3%. "
    b"The renewal deadline for the Orion contract is 15 September 2027."
)
PROMPTS = [
    ("Summarize", ":material/short_text:", "Summarize the main points of the selected documents."),
    (
        "Key figures",
        ":material/bar_chart:",
        "Which key figures and financial metrics are reported?",
    ),
    ("Deadlines", ":material/event:", "Which deadlines and obligations are mentioned?"),
]
STATUS = {
    "verified": "Verified against sources",
    "general": "General guidance",
    "no_context": "No matching excerpts",
    "unverified": "Unable to verify",
}


def sidebar(api: DocumentAPI, settings: UISettings) -> tuple[Filters, int]:
    documents: dict[str, UploadResult] = st.session_state.setdefault("documents", {})
    st.subheader("Documents")
    file = st.file_uploader(
        "Upload a PDF or TXT file",
        type=["pdf", "txt"],
        label_visibility="collapsed",
        max_upload_size=ceil(settings.max_upload_bytes / 1024**2),
    )
    upload = st.button(
        "Index document",
        icon=":material/add:",
        type="primary",
        width="stretch",
        disabled=file is None,
    )
    sample = api.demo_mode and st.button(
        "Try a sample report",
        icon=":material/science:",
        width="stretch",
        help="Index a short fictional report in the demo collection.",
    )
    if sample or (upload and file is not None):
        name, content = (
            ("sample-report.txt", SAMPLE)
            if sample or file is None
            else (file.name, file.getvalue())
        )
        if len(content) > settings.max_upload_bytes:
            st.error(f"Choose a file up to {settings.max_upload_bytes:,} bytes.")
        else:
            try:
                with st.spinner("Indexing document…"):
                    result = api.upload(name, content)
            except RequestFailed as exc:
                st.error(str(exc))
            else:
                documents[result.document_id] = result
                st.session_state.scope = result.document_id
                st.session_state.page = None
                st.session_state.filename = ""
                if sample:
                    st.success("Sample ready. Ask “How did revenue change in Q2?”")
                else:
                    st.success(f"Indexed {result.chunks} excerpt(s).")
    st.divider()

    def label(doc_id: str) -> str:
        if not doc_id:
            return "All indexed documents"
        return f"{documents[doc_id].filename} ({doc_id[:8]})"

    selected = st.selectbox(
        "Search in",
        ["", *documents],
        format_func=label,
        key="scope",
        help="New uploads are selected automatically. All documents includes earlier sessions.",
    )
    with st.expander("Search settings", icon=":material/tune:"):
        filename = None
        if not selected:
            filename = (
                st.text_input(
                    "Exact filename", max_chars=255, key="filename", placeholder="Any file"
                ).strip()
                or None
            )
        page = st.number_input(
            "Page", min_value=1, step=1, value=None, placeholder="Any page", key="page"
        )
        limit = st.slider("Maximum excerpts", 1, 16, 6)
    return Filters(document_id=selected or None, filename=filename, page=page), limit


def render_answer(answer: Answer) -> None:
    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        if answer.status == "verified":
            st.badge(STATUS[answer.status], icon=":material/check_circle:", color="green")
        else:
            st.badge(STATUS[answer.status], color="gray")
        if answer.context_truncated:
            st.warning("Partial summary. Increase the excerpt limit or narrow your search.")
        # Treat model output, filenames and document content as plain text.
        st.text(answer.answer)
        if answer.sources:
            with st.expander(f"Sources ({len(answer.sources)})", icon=":material/description:"):
                for source in answer.sources:
                    with st.container(border=True):
                        st.text(f"[{source.citation}]  {source.filename}")
                        st.caption(f"Page {source.page}  /  Excerpt {source.chunk_index + 1}")
                        st.text(source.text)
                        st.code(source.document_id, language=None)
        with st.expander("Agent trace", icon=":material/route:"):
            st.text("  →  ".join(answer.trace))


def chat(api: DocumentAPI, filters: Filters, limit: int) -> None:
    history: list[tuple[str, Answer]] = st.session_state.setdefault("history", [])
    title, clear = st.columns([3, 1], vertical_alignment="center")
    title.title("Document chat")
    if clear.button(
        "New chat",
        icon=":material/edit_square:",
        disabled=not history,
        help="Clear this conversation and keep your indexed documents.",
    ):
        history.clear()
        st.rerun()
    for question, answer in history:
        with st.chat_message("user"):
            st.text(question)
        render_answer(answer)

    prompt = st.chat_input("Ask a question about your documents", max_chars=2000)
    if not history:
        st.write("Ask about a business document and check the excerpts behind each answer.")
        with st.container(border=True):
            st.markdown("**Start with a question**")
            st.caption("Index a file in the sidebar or search the existing collection.")
            for column, (label, icon, suggestion) in zip(st.columns(3), PROMPTS, strict=True):
                if column.button(label, icon=icon, width="stretch", help=suggestion):
                    prompt = suggestion
    if prompt and prompt.strip():
        request = Question(question=prompt, filters=filters, top_k=limit)
        with st.chat_message("user"):
            st.text(request.question)
        try:
            with st.spinner("Checking the documents…"):
                response = api.ask(request)
        except RequestFailed as exc:
            st.error(str(exc))
        else:
            history.append((request.question, response))
            del history[:-30]
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Document chat | Enterprise RAG", page_icon=":material/auto_stories:"
    )
    settings = UISettings()
    with st.sidebar:
        st.markdown("### :primary[:material/auto_stories:] Enterprise RAG")
        connection = st.container(horizontal=True, vertical_alignment="center")
        with connection.popover("API key", icon=":material/key:", width="content"):
            key = st.text_input("API key", type="password", help="Only needed for protected APIs.")
    headers = {"X-API-Key": key} if key else {}
    with httpx.Client(
        base_url=str(settings.rag_api_url),
        headers=headers,
        timeout=httpx.Timeout(180, connect=5),
        trust_env=False,
    ) as client:
        api = DocumentAPI(client)
        if api.ready():
            connection.badge("Local demo" if api.demo_mode else "Connected", color="green")
            if api.demo_mode:
                st.sidebar.caption("Local keyword search and quoted answers. No model key needed.")
        else:
            connection.badge("Offline", color="red")
            st.warning("API unavailable. Check the API address and Qdrant.")
            if st.button("Reconnect", icon=":material/refresh:"):
                st.rerun()
        with st.sidebar:
            filters, limit = sidebar(api, settings)
        chat(api, filters, limit)


if __name__ == "__main__":
    main()
