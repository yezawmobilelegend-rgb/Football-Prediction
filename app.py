import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
import streamlit as st

DB_PATH = Path("mix555_local.db")
MAX_STAKE = 100_000
MIN_MIX_LEGS = 3
MAX_MIX_LEGS = 7
MIX_TAX_RATE = 0.20  # 20% အကောက်

st.set_page_config(page_title="555 Mix Compact (Streamlit)", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(16, 185, 129, 0.14), transparent 36%),
            radial-gradient(circle at 90% 10%, rgba(56, 189, 248, 0.12), transparent 34%),
            #090d14;
        color: #e6edf3;
        font-family: 'Inter', sans-serif;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }

    /* Hero header */
    .hero-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(15, 23, 42, 0.92) 55%, rgba(245, 158, 11, 0.14));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, #ffffff, #6ee7b7, #fbbf24);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        margin-top: 4px;
        color: #94a3b8;
        font-size: 0.85rem;
    }

    /* Stylish segmented tab bar */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.82);
        padding: 7px;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        overflow-x: auto;
        scrollbar-width: none;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    div[data-testid="stTabs"] [data-baseweb="tab"] {
        height: 44px;
        border-radius: 10px;
        padding: 0 16px;
        color: #94a3b8;
        font-weight: 700;
        font-size: 0.88rem;
        white-space: nowrap;
        background: transparent;
        border: 1px solid transparent;
        transition: all 0.18s ease;
    }
    div[data-testid="stTabs"] [data-baseweb="tab"]:hover {
        color: #f8fafc;
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(148, 163, 184, 0.25);
        transform: translateY(-1px);
    }
    div[data-testid="stTabs"] [aria-selected="true"] {
        color: #06281e !important;
        background: linear-gradient(135deg, #34d399, #10b981) !important;
        border-color: rgba(167, 243, 208, 0.6) !important;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.32);
    }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Compact 555 Mix board */
    .mix-header {
        background: linear-gradient(90deg, #132238, #192b45);
        color: #f1f5f9;
        padding: 9px 13px;
        border-radius: 12px 12px 0 0;
        font-size: 0.86rem;
        font-weight: 700;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-bottom: none;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .mix-pill {
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(110, 231, 183, 0.35);
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
    }
    .mix-line {
        background: rgba(15, 23, 42, 0.92);
        color: #e2e8f0;
        padding: 8px 13px;
        font-size: 0.88rem;
        border-left: 1px solid rgba(148, 163, 184, 0.2);
        border-right: 1px solid rgba(148, 163, 184, 0.2);
        border-top: 1px solid rgba(148, 163, 184, 0.12);
        margin-top: 6px;
    }
    .mix-id {
        color: #fbbf24;
        font-weight: 800;
        margin-right: 6px;
    }

    /* Sidebar user card */
    .user-card {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.14), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-radius: 12px;
        padding: 12px 14px;
        margin: 6px 0 12px 0;
        color: #f8fafc;
    }
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
    }
    .badge-win { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45); }
    .badge-lose { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }
    .badge-pending { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def parse_match_line(line: str) -> dict:
    """
    Parses lines like:
      PSG 1-50 Vs လိုင်ယွန်/4+20
      ဘိုင်ယန် 1-80 Vs ဟော့ဖန်ဟိန်း/4-20
    """
    cleaned = " ".join(line.strip().split())
    parts = re.split(r"\s+(?:vs|v|VS|Vs)\s+", cleaned, maxsplit=1)
    if len(parts) != 2:
        return {"home": cleaned, "hdp_text": "-", "away": "", "ou_text": "-"}

    left, right = parts[0].strip(), parts[1].strip()
    if "/" in right:
        away, ou_text = [x.strip() for x in right.split("/", 1)]
    else:
        away, ou_text = right, "-"

    m = re.match(r"^(.*?)\s+([+-]?\d*(?:[+-]\d+|=))$", left)
    if m:
        home = m.group(1).strip()
        hdp_text = m.group(2).strip()
    else:
        home = left
        hdp_text = "-"

    return {"home": home, "hdp_text": hdp_text, "away": away, "ou_text": ou_text or "-"}


def record_ledger(conn, user_id: int, entry_type: str, amount: float, detail: str):
    bal = conn.execute("SELECT balance FROM users WHERE id = ?", (user_id,)).fetchone()["balance"]
    conn.execute(
        """
        INSERT INTO ledger (user_id, created_at, entry_type, amount, balance_after, detail)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), entry_type, amount, bal, detail),
    )


def adjust_user_balance(user_id: int, delta: float, entry_type: str, detail: str):
    with get_conn() as conn:
        conn.execute("UPDATE users SET balance = balance + ? WHERE id = ?", (delta, user_id))
        record_ledger(conn, user_id, entry_type, delta, detail)


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                balance REAL NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_line TEXT NOT NULL DEFAULT '',
                home TEXT NOT NULL DEFAULT '',
                hdp_text TEXT NOT NULL DEFAULT '-',
                away TEXT NOT NULL DEFAULT '',
                ou_text TEXT NOT NULL DEFAULT '-',
                home_odds REAL NOT NULL DEFAULT 1.90,
                away_odds REAL NOT NULL DEFAULT 1.90,
                over_odds REAL NOT NULL DEFAULT 1.90,
                under_odds REAL NOT NULL DEFAULT 1.90,
                status TEXT NOT NULL DEFAULT 'OPEN'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS slips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                slip_type TEXT NOT NULL,
                stake REAL NOT NULL,
                gross_payout REAL NOT NULL,
                tax_amount REAL NOT NULL,
                net_payout REAL NOT NULL,
                legs_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                settled_credited INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                entry_type TEXT NOT NULL,
                amount REAL NOT NULL,
                balance_after REAL NOT NULL,
                detail TEXT NOT NULL
            )
            """
        )

        # Safe schema migrations for legacy SQLite files
        match_cols = _table_columns(conn, "matches")
        match_migrations = [
            ("raw_line", "TEXT NOT NULL DEFAULT ''"),
            ("home", "TEXT NOT NULL DEFAULT ''"),
            ("hdp_text", "TEXT NOT NULL DEFAULT '-'"),
            ("away", "TEXT NOT NULL DEFAULT ''"),
            ("ou_text", "TEXT NOT NULL DEFAULT '-'"),
            ("home_odds", "REAL NOT NULL DEFAULT 1.90"),
            ("away_odds", "REAL NOT NULL DEFAULT 1.90"),
            ("over_odds", "REAL NOT NULL DEFAULT 1.90"),
            ("under_odds", "REAL NOT NULL DEFAULT 1.90"),
            ("status", "TEXT NOT NULL DEFAULT 'OPEN'"),
        ]
        for col, col_def in match_migrations:
            if col not in match_cols:
                conn.execute(f"ALTER TABLE matches ADD COLUMN {col} {col_def}")

        slip_cols = _table_columns(conn, "slips")
        if "user_id" not in slip_cols:
            conn.execute("ALTER TABLE slips ADD COLUMN user_id INTEGER NOT NULL DEFAULT 1")
        if "settled_credited" not in slip_cols:
            conn.execute("ALTER TABLE slips ADD COLUMN settled_credited INTEGER NOT NULL DEFAULT 0")

        if conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"] == 0:
            conn.executemany(
                "INSERT INTO users (username, balance, note) VALUES (?, ?, ?)",
                [
                    ("user01", 500000, "Demo account"),
                    ("user02", 250000, "Demo account"),
                ],
            )

        if conn.execute("SELECT COUNT(*) AS c FROM matches").fetchone()["c"] == 0:
            seed_lines = [
                "PSG 1-50 Vs လိုင်ယွန်/4+20",
                "ဘိုင်ယန် 1-80 Vs ဟော့ဖန်ဟိန်း/4-20",
                "အာဆင်နယ် 0-50 Vs ချဲလ်ဆီး/2+80",
                "လီဗာပူး 0-25 Vs မန်စီးတီး/3=",
            ]
            for line in seed_lines:
                p = parse_match_line(line)
                conn.execute(
                    """
                    INSERT INTO matches
                    (raw_line, home, hdp_text, away, ou_text, home_odds, away_odds, over_odds, under_odds)
                    VALUES (?, ?, ?, ?, ?, 1.90, 1.90, 1.90, 1.90)
                    """,
                    (line, p["home"], p["hdp_text"], p["away"], p["ou_text"]),
                )


def init_session():
    if "slip_mode" not in st.session_state:
        st.session_state.slip_mode = "MIX"
    if "legs" not in st.session_state:
        st.session_state.legs = []
    if "active_user_id" not in st.session_state:
        with get_conn() as conn:
            row = conn.execute("SELECT id FROM users ORDER BY id ASC LIMIT 1").fetchone()
            st.session_state.active_user_id = row["id"] if row else None


def toggle_leg(leg: dict):
    mode = st.session_state.slip_mode
    existing_idx = next((i for i, x in enumerate(st.session_state.legs) if x["key"] == leg["key"]), None)
    if existing_idx is not None:
        st.session_state.legs.pop(existing_idx)
        return

    st.session_state.legs = [x for x in st.session_state.legs if x["match_id"] != leg["match_id"]]

    if mode == "SINGLE":
        st.session_state.legs = [leg]
    else:
        if len(st.session_state.legs) >= MAX_MIX_LEGS:
            st.toast(f"မောင်းအတွက် အများဆုံး {MAX_MIX_LEGS} သင်းသာ ရွေးနိုင်ပါသည်။", icon="⚠️")
            return
        st.session_state.legs.append(leg)


def calc_payout(mode: str, stake: float, legs: list[dict]):
    if not legs or stake <= 0:
        return 0.0, 0.0, 0.0
    if mode == "SINGLE":
        gross = stake * legs[0]["odds"]
        return gross, 0.0, gross
    gross = stake
    for leg in legs:
        gross *= leg["odds"]
    tax = gross * MIX_TAX_RATE
    net = gross - tax
    return gross, tax, net


def validate_slip(mode: str, stake: float, legs: list[dict], user_balance: float) -> list[str]:
    errors = []
    if stake <= 0:
        errors.append("လောင်းကြေး ထည့်ပါ။")
    if stake > MAX_STAKE:
        errors.append(f"Max limit မှာ {MAX_STAKE:,} ကျပ် ဖြစ်ပါသည်။")
    if stake > user_balance:
        errors.append(f"User လက်ကျန်ငွေ မလုံလောက်ပါ ({user_balance:,.0f} ကျပ်)။")

    if mode == "SINGLE":
        if len(legs) != 1:
            errors.append("ဘော်ဒီအတွက် ၁ သင်းသာ ရွေးပါ။")
    else:
        if not (MIN_MIX_LEGS <= len(legs) <= MAX_MIX_LEGS):
            errors.append(f"မောင်းအတွက် {MIN_MIX_LEGS}–{MAX_MIX_LEGS} သင်း ရွေးရပါမည်။")
        if not any(leg["market"] == "HDP" for leg in legs):
            errors.append("ဂိုးပေါင်းချည်း ရွေးမရပါ — ဘော်ဒီ/HDP အနည်းဆုံး ၁ သင်း ပါရပါမည်။")
    return errors


def place_slip(user_id: int, mode: str, stake: float, legs: list[dict]):
    gross, tax, net = calc_payout(mode, stake, legs)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        bal = conn.execute("SELECT balance FROM users WHERE id = ?", (user_id,)).fetchone()["balance"]
        if bal < stake:
            raise ValueError("Insufficient balance")
        conn.execute("UPDATE users SET balance = ? WHERE id = ?", (bal - stake, user_id))
        cur = conn.execute(
            """
            INSERT INTO slips
            (user_id, created_at, slip_type, stake, gross_payout, tax_amount, net_payout, legs_json, status, settled_credited)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0)
            """,
            (user_id, now, mode, stake, gross, tax, net, json.dumps(legs, ensure_ascii=False)),
        )
        record_ledger(conn, user_id, "BET_DEBIT", -stake, f"Slip #{cur.lastrowid} ({mode}) stake deducted")


def settle_slip(slip_id: int, new_status: str):
    with get_conn() as conn:
        slip = conn.execute("SELECT * FROM slips WHERE id = ?", (slip_id,)).fetchone()
        if not slip:
            return
        user_id = slip["user_id"]
        net = float(slip["net_payout"])
        credited = int(slip["settled_credited"])

        if new_status == "WIN":
            if credited == 0:
                conn.execute("UPDATE users SET balance = balance + ? WHERE id = ?", (net, user_id))
                conn.execute("UPDATE slips SET status = 'WIN', settled_credited = 1 WHERE id = ?", (slip_id,))
                record_ledger(conn, user_id, "WIN_CREDIT", +net, f"Slip #{slip_id} (+) credited")
            else:
                conn.execute("UPDATE slips SET status = 'WIN' WHERE id = ?", (slip_id,))
        else:
            if credited == 1:
                conn.execute("UPDATE users SET balance = balance - ? WHERE id = ?", (net, user_id))
                record_ledger(conn, user_id, "REVERT_CREDIT", -net, f"Slip #{slip_id} credit reverted")
            conn.execute("UPDATE slips SET status = ?, settled_credited = 0 WHERE id = ?", (new_status, slip_id))


def render_matches_compact():
    with get_conn() as conn:
        matches = [dict(r) for r in conn.execute("SELECT * FROM matches ORDER BY id DESC").fetchall()]

    if not matches:
        st.info("ပွဲစဉ် မရှိသေးပါ။ Admin tab မှ ထည့်သွင်းပါ။")
        return

    selected_keys = {x["key"] for x in st.session_state.legs}

    st.markdown(
        f'<div class="mix-header"><span>⚡ 555 MIX COMPACT BOARD</span><span class="mix-pill">{len(matches)} MATCHES · NO LEAGUE SPLIT</span></div>',
        unsafe_allow_html=True,
    )

    for m in matches:
        home = m.get("home") or ""
        away = m.get("away") or "Away"
        hdp_text = m.get("hdp_text") or "-"
        ou_text = m.get("ou_text") or "-"
        line_text = m.get("raw_line") or f"{home} {hdp_text} Vs {away}/{ou_text}"

        st.markdown(
            f'<div class="mix-line"><span class="mix-id">#{m["id"]}</span>{line_text}</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)

        k_h = f"{m['id']}_HDP_HOME"
        if c1.button(
            f"HDP {home} ({hdp_text})",
            key=k_h,
            type="primary" if k_h in selected_keys else "secondary",
            use_container_width=True,
        ):
            toggle_leg({
                "key": k_h, "match_id": m["id"], "market": "HDP",
                "label": f"{home} HDP ({hdp_text})", "odds": float(m.get("home_odds") or 1.90),
            })
            st.rerun()

        k_a = f"{m['id']}_HDP_AWAY"
        if c2.button(
            f"HDP {away}",
            key=k_a,
            type="primary" if k_a in selected_keys else "secondary",
            use_container_width=True,
        ):
            toggle_leg({
                "key": k_a, "match_id": m["id"], "market": "HDP",
                "label": f"{away} HDP ({hdp_text})", "odds": float(m.get("away_odds") or 1.90),
            })
            st.rerun()

        k_o = f"{m['id']}_OU_OVER"
        if c3.button(
            f"Over ({ou_text})",
            key=k_o,
            type="primary" if k_o in selected_keys else "secondary",
            use_container_width=True,
        ):
            toggle_leg({
                "key": k_o, "match_id": m["id"], "market": "OU",
                "label": f"{home} Over ({ou_text})", "odds": float(m.get("over_odds") or 1.90),
            })
            st.rerun()

        k_u = f"{m['id']}_OU_UNDER"
        if c4.button(
            f"Under ({ou_text})",
            key=k_u,
            type="primary" if k_u in selected_keys else "secondary",
            use_container_width=True,
        ):
            toggle_leg({
                "key": k_u, "match_id": m["id"], "market": "OU",
                "label": f"{home} Under ({ou_text})", "odds": float(m.get("under_odds") or 1.90),
            })
            st.rerun()


def render_sidebar_slip():
    with get_conn() as conn:
        users = [dict(r) for r in conn.execute("SELECT * FROM users ORDER BY username ASC").fetchall()]

    if not users:
        st.warning("User account မရှိသေးပါ။")
        return

    user_map = {u["id"]: u for u in users}
    user_ids = [u["id"] for u in users]
    if st.session_state.active_user_id not in user_map:
        st.session_state.active_user_id = user_ids[0]

    selected_uid = st.selectbox(
        "👤 User Account",
        options=user_ids,
        index=user_ids.index(st.session_state.active_user_id),
        format_func=lambda uid: f"{user_map[uid]['username']} ({user_map[uid]['balance']:,.0f} ကျပ်)",
    )
    st.session_state.active_user_id = selected_uid
    active_user = user_map[selected_uid]

    st.markdown(
        f'<div class="user-card"><div style="font-size:0.8rem;color:#94a3b8;">ACTIVE ACCOUNT</div>'
        f'<div style="font-size:1.05rem;font-weight:800;">{active_user["username"]}</div>'
        f'<div style="font-size:1.1rem;color:#6ee7b7;font-weight:700;margin-top:4px;">{active_user["balance"]:,.0f} ကျပ်</div></div>',
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "အမျိုးအစား",
        options=["MIX", "SINGLE"],
        format_func=lambda x: "မောင်း (3–7 · 20%)" if x == "MIX" else "ဘော်ဒီ (1)",
        index=0 if st.session_state.slip_mode == "MIX" else 1,
    )
    if mode != st.session_state.slip_mode:
        st.session_state.slip_mode = mode
        if mode == "SINGLE" and len(st.session_state.legs) > 1:
            st.session_state.legs = st.session_state.legs[:1]
        st.rerun()

    legs = st.session_state.legs
    hdp_cnt = sum(1 for x in legs if x["market"] == "HDP")
    st.caption(f"ရွေးပြီး: {len(legs)} | HDP: {hdp_cnt} | O/U: {len(legs) - hdp_cnt}")

    for i, leg in enumerate(legs):
        col_l, col_r = st.columns([5, 1])
        col_l.caption(f"{i+1}. {leg['label']} [{leg['market']}]")
        if col_r.button("✕", key=f"rm_{leg['key']}"):
            st.session_state.legs.pop(i)
            st.rerun()

    stake = st.number_input("လောင်းကြေး (Max 100,000)", min_value=0, max_value=MAX_STAKE, step=5000, value=10000)
    gross, tax, net = calc_payout(mode, float(stake), legs)

    st.write(f"Gross: **{gross:,.0f}**")
    if mode == "MIX":
        st.write(f"အကောက် 20%: **-{tax:,.0f}**")
    st.write(f"(+) ခန့်မှန်း: **{net:,.0f} ကျပ်**")

    errors = validate_slip(mode, float(stake), legs, float(active_user["balance"]))
    for e in errors:
        st.error(e)

    c1, c2 = st.columns(2)
    if c1.button("ထိုးမည်", type="primary", disabled=bool(errors), use_container_width=True):
        place_slip(selected_uid, mode, float(stake), legs)
        st.session_state.legs = []
        st.success("လောင်းကြေးနှုတ်ပြီး စလစ်တင်ပြီးပါပြီ။")
        st.rerun()
    if c2.button("ရှင်း", use_container_width=True):
        st.session_state.legs = []
        st.rerun()


def render_admin_tab():
    st.subheader("Admin — ကြေးတန်းစာရင်း ထည့်သွင်းခြင်း")
    st.caption("ဥပမာ: `PSG 1-50 Vs လိုင်ယွန်/4+20` (တစ်ကြောင်းချင်း သို့မဟုတ် အများအပြား ကူးထည့်နိုင်)")

    with st.form("bulk_odds_form", clear_on_submit=True):
        raw_text = st.text_area(
            "ကြေးစာရင်း",
            height=130,
            placeholder="PSG 1-50 Vs လိုင်ယွန်/4+20\nဘိုင်ယန် 1-80 Vs ဟော့ဖန်ဟိန်း/4-20",
        )
        col_o1, col_o2, col_o3, col_o4 = st.columns(4)
        h_odds = col_o1.number_input("Home Odds", value=1.90, step=0.01)
        a_odds = col_o2.number_input("Away Odds", value=1.90, step=0.01)
        o_odds = col_o3.number_input("Over Odds", value=1.90, step=0.01)
        u_odds = col_o4.number_input("Under Odds", value=1.90, step=0.01)

        if st.form_submit_button("စာရင်းသွင်းမည်", type="primary"):
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            if not lines:
                st.error("ကြေးစာရင်း ထည့်ပါ။")
            else:
                with get_conn() as conn:
                    for ln in lines:
                        p = parse_match_line(ln)
                        conn.execute(
                            """
                            INSERT INTO matches
                            (raw_line, home, hdp_text, away, ou_text, home_odds, away_odds, over_odds, under_odds)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (ln, p["home"], p["hdp_text"], p["away"], p["ou_text"], h_odds, a_odds, o_odds, u_odds),
                        )
                st.success(f"ပွဲစဉ် {len(lines)} ခု ထည့်ပြီးပါပြီ။")
                st.rerun()

    st.divider()
    st.subheader("ပွဲစဉ်များ ဖျက်ရန်")
    with get_conn() as conn:
        rows = [dict(r) for r in conn.execute("SELECT id, raw_line, home, hdp_text, away, ou_text FROM matches ORDER BY id DESC").fetchall()]
    for r in rows:
        label = r.get("raw_line") or f"{r.get('home','')} {r.get('hdp_text','-')} Vs {r.get('away','')}/{r.get('ou_text','-')}"
        c1, c2 = st.columns([8, 1])
        c1.write(f"#{r['id']} — {label}")
        if c2.button("ဖျက်", key=f"del_m_{r['id']}"):
            with get_conn() as conn:
                conn.execute("DELETE FROM matches WHERE id = ?", (r["id"],))
            st.rerun()


def render_users_tab():
    st.subheader("User Accounts & Balance Management")
    with st.form("create_user_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        uname = c1.text_input("Username")
        init_bal = c2.number_input("စတင်ထည့်မည့် ငွေပမာဏ", min_value=0.0, value=100000.0, step=10000.0)
        note = c3.text_input("မှတ်ချက်", value="")
        if st.form_submit_button("Account ဖွင့်မည်", type="primary"):
            if not uname.strip():
                st.error("Username ထည့်ပါ။")
            else:
                try:
                    with get_conn() as conn:
                        cur = conn.execute(
                            "INSERT INTO users (username, balance, note) VALUES (?, ?, ?)",
                            (uname.strip(), float(init_bal), note.strip()),
                        )
                        record_ledger(conn, cur.lastrowid, "OPENING_BALANCE", float(init_bal), "Account created")
                    st.success("Account ဖွင့်ပြီးပါပြီ။")
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("ဒီ Username ရှိပြီးသား ဖြစ်နေပါတယ်။")

    st.divider()
    with get_conn() as conn:
        users = [dict(r) for r in conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()]

    for u in users:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
            c1.markdown(f"**{u['username']}**  \n`{u['note']}`")
            c2.metric("လက်ကျန်ငွေ", f"{u['balance']:,.0f} ကျပ်")
            adj_amt = c3.number_input("ထည့်/နုတ် ပမာဏ", min_value=0.0, step=10000.0, value=50000.0, key=f"adj_{u['id']}")
            with c4:
                b_add, b_sub = st.columns(2)
                if b_add.button("(+) ထည့်", key=f"add_{u['id']}", use_container_width=True):
                    adjust_user_balance(u["id"], +float(adj_amt), "MANUAL_TOPUP", "Admin top-up")
                    st.rerun()
                if b_sub.button("(-) နုတ်", key=f"sub_{u['id']}", use_container_width=True):
                    adjust_user_balance(u["id"], -float(adj_amt), "MANUAL_DEDUCT", "Admin deduct")
                    st.rerun()

    st.divider()
    st.subheader("Balance Ledger (အဝင်/အထွက် မှတ်တမ်း)")
    with get_conn() as conn:
        logs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT l.*, u.username
                FROM ledger l LEFT JOIN users u ON l.user_id = u.id
                ORDER BY l.id DESC LIMIT 100
                """
            ).fetchall()
        ]
    if logs:
        st.dataframe(logs, use_container_width=True, hide_index=True)


def render_history_tab():
    st.subheader("စလစ်မှတ်တမ်း & Settlement")
    with get_conn() as conn:
        slips = [
            dict(r)
            for r in conn.execute(
                """
                SELECT s.*, COALESCE(u.username, 'user01') AS username
                FROM slips s LEFT JOIN users u ON s.user_id = u.id
                ORDER BY s.id DESC
                """
            ).fetchall()
        ]

    if not slips:
        st.info("စလစ် မရှိသေးပါ။")
        return

    for s in slips:
        legs = json.loads(s["legs_json"])
        status = s["status"]
        badge_cls = "badge-win" if status == "WIN" else ("badge-lose" if status == "LOSE" else "badge-pending")
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 3])
            c1.markdown(
                f"**#{s['id']}** · `{s['username']}` · `{s['slip_type']}` "
                f'<span class="badge {badge_cls}">{status}</span>',
                unsafe_allow_html=True,
            )
            c2.caption(s["created_at"])
            c3.write(f"Stake: **-{s['stake']:,.0f}** | (+) Win: **+{s['net_payout']:,.0f}**")

            for leg in legs:
                st.caption(f"• {leg['label']} ({leg['market']})")

            b1, b2, b3 = st.columns(3)
            if b1.button("WIN (+ ပေါင်း)", key=f"win_{s['id']}", use_container_width=True):
                settle_slip(s["id"], "WIN")
                st.rerun()
            if b2.button("LOSE", key=f"lose_{s['id']}", use_container_width=True):
                settle_slip(s["id"], "LOSE")
                st.rerun()
            if b3.button("PENDING", key=f"pend_{s['id']}", use_container_width=True):
                settle_slip(s["id"], "PENDING")
                st.rerun()


init_db()
init_session()

with get_conn() as conn:
    match_cnt = conn.execute("SELECT COUNT(*) AS c FROM matches").fetchone()["c"]
    user_cnt = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
    pending_cnt = conn.execute("SELECT COUNT(*) AS c FROM slips WHERE status = 'PENDING'").fetchone()["c"]

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">⚽ 555 MIX COMPACT</div>
        <div class="hero-sub">Manual Odds · မောင်း 3–7 သင်း · အကောက် 20% · ဘော်ဒီ/HDP ≥ 1 · Max 100,000 MMK</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    render_sidebar_slip()

t1, t2, t3, t4 = st.tabs([
    f"📋 ကြေးစာရင်း ({match_cnt})",
    "🛠️ Admin ထည့်ရန်",
    f"👤 Users & Balance ({user_cnt})",
    f"🧾 စလစ်မှတ်တမ်း ({pending_cnt})",
])
with t1:
    render_matches_compact()
with t2:
    render_admin_tab()
with t3:
    render_users_tab()
with t4:
    render_history_tab()
