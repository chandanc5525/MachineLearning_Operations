"""Shared helpers for the UI pages: one API client per browser session, and the sign-in gate."""
import streamlit as st

from api_client import ApiError, ChurnApiClient, setting

DEFAULT_URL = "http://localhost:8000"


def client() -> ChurnApiClient:
    if "client" not in st.session_state:
        st.session_state.client = ChurnApiClient(setting("API_URL", DEFAULT_URL))
    return st.session_state.client


def sidebar_login() -> bool:
    """Show the sign-in box in the sidebar. Returns True once we hold a token."""
    api = client()
    with st.sidebar:
        st.caption(f"API: {api.base_url}")
        if api.token:
            st.success("Signed in")
            if st.button("Sign out"):
                api.token = None
                st.rerun()
            return True
        with st.form("login"):
            user = st.text_input("Username", value=setting("API_USERNAME", "") or "")
            pwd = st.text_input("Password", type="password", value=setting("API_PASSWORD", "") or "")
            if st.form_submit_button("Sign in", type="primary"):
                try:
                    api.login(user, pwd)
                    st.rerun()
                except ApiError as e:
                    st.error(str(e))
    return False


def require_login():
    if not sidebar_login():
        st.info("Sign in from the sidebar to use this page.")
        st.stop()


def show_api_error(e: ApiError):
    st.error(str(e))
    for d in e.details:
        st.write(f"- **{d.get('field', '')}**: {d.get('message', d)}")
