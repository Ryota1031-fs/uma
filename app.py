"""競馬予想の画面（Streamlit）。  起動: streamlit run app.py"""
import hmac
import importlib
import sys
from pathlib import Path

import streamlit as st

import keiba_yosou

# 更新でプログラムが新しくなっても、Streamlit は読み込み済みの部品を使い続ける。
# 部品のファイルが変わっていたら読み込み直し、古いモデルや表のキャッシュも捨てる。
_SRC = Path(__file__).resolve().parent / "keiba_yosou"
_ORDER = ["jra", "download", "parse", "dataset", "features", "model", "backtest", "predict",
          "live", "odds", "simulate", "ui", "discord", "update", "guide_stats"]
_stamp = max(p.stat().st_mtime for p in _SRC.glob("*.py"))
if getattr(keiba_yosou, "_stamp", None) != _stamp:
    for name in _ORDER:
        mod = sys.modules.get(f"keiba_yosou.{name}")
        if mod is not None:
            importlib.reload(mod)
    st.cache_data.clear()
    st.cache_resource.clear()
keiba_yosou._stamp = _stamp

st.set_page_config(page_title="競馬予想", page_icon="🏇", layout="wide")


def _password() -> str:
    """Web版の管理画面（Secrets）に app_password があれば、それを知っている人だけが見られる。PC版では空。"""
    try:
        return st.secrets.get("app_password", "")
    except Exception:  # Secrets が未設定
        return ""


pw = _password()
if pw and not st.session_state.get("unlocked"):
    st.markdown("### 🏇 競馬予想")
    typed = st.text_input("パスワード", type="password")
    if typed and hmac.compare_digest(typed, pw):
        st.session_state["unlocked"] = True
        st.rerun()
    elif typed:
        st.error("パスワードが違います。")
    st.stop()

st.navigation([
    st.Page("views/yosou.py", title="予想", icon="🏇", default=True),
    st.Page("views/guide.py", title="見方ガイド", icon="📖"),
]).run()
