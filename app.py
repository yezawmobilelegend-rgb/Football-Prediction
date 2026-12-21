
import json
import sqlite3
from datetime import datetime
from pathlib import Path
import streamlit as st

DB_PATH = Path("mix555_local.db")
MAX_STAKE = 100_000
MIN_MIX_LEGS = 3
MAX_MIX_LEGS = 7
MIX_TAX_RATE = 0.20  # 20% အကောက်

st.set_page_config(page_title="555 Mix Local (Streamlit)", layout="wide")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                league TEXT NOT NULL,
                kickoff TEXT NOT NULL,
                home TEXT NOT NULL,
                away TEXT NOT NULL,
                hdp_line TEXT NOT NULL,
                home_hdp_odds REAL NOT NULL,
                away_hdp_odds REAL NOT NULL,
                ou_line TEXT NOT NULL,
                over_odds REAL NOT NULL,
                under_odds REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS slips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                slip_type TEXT NOT NULL,
                stake INTEGER NOT NULL,
                gross_payout REAL NOT NULL,
                tax_amount REAL NOT NULL,
                net_payout REAL NOT NULL,
                legs_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING'
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) AS c FROM matches").fetchone()["c"]
        if count == 0:
            seed_matches = [
                ("Premier League", "22:00", "Arsenal", "Chelsea", "-0.5", 1.92, 1.94, "2.5", 1.88, 1.96),
                ("Premier League", "00:30", "Liverpool", "Man City", "-0.25", 1.95, 1.90, "3.0", 1.90, 1.92),
                ("La Liga", "01:30", "Real Madrid", "Sevilla", "-1.25", 1.86, 1.98, "3.0", 1.85, 1.97),
                ("Serie A", "02:15", "Inter Milan", "Napoli", "-0.5", 1.90, 1.95, "2.5", 1.94, 1.88),
                ("Bundesliga", "21:00", "Dortmund", "Leipzig", "0.0", 1.93, 1.92, "2.75", 1.89, 1.93),
                ("Ligue 1", "02:30", "PSG", "Lyon", "-1.5", 1.88, 1.96, "3.25", 1.91, 1.90),
            ]
            conn.executemany(
                """
                INSERT INTO matches
                (league, kickoff, home, away, hdp_line, home_hdp_odds, away_hdp_odds, ou_line, over_odds, under_odds)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_matches,
            )


def init_session():
    if "slip_mode" not in st.session_state:
        st.session_state.slip_mode = "MIX"  # "SINGLE" or "MIX"
    if "legs" not in st.session_state:
        st.session_state.legs = []  # list of dicts: key, match_id, label, market, side, odds


def toggle_leg(leg: dict):
    mode = st.session_state.slip_mode
    existing_idx = next((i for i, x in enumerate(st.session_state.legs) if x["key"] == leg["key"]), None)

    if existing_idx is not None:
        st.session_state.legs.pop(existing_idx)
        return

    # Remove another selection from the same match so one slip doesn't conflict
    st.session_state.legs = [x for x in st.session_state.legs if x["match_id"] != leg["match_id"]]

    if mode == "SINGLE":
        st.session_state.legs = [leg]
    else:
        if len(st.session_state.legs) >= MAX_MIX_LEGS:
            st.toast(f"မောင်းအတွက် အများဆုံး {MAX_MIX_LEGS} သင်းသာ ရွေးချယ်နိုင်ပါသည်။", icon="⚠️")
            return
        st.session_state.legs.append(leg)


def calc_payout(mode: str, stake: int, legs: list[dict]):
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


def validate_slip(mode: str, stake: int, legs: list[dict]) -> list[str]:
    errors = []
    if stake <= 0:
        errors.append("လောင်းကြေးပမာဏ ထည့်ပါ။")
    if stake > MAX_STAKE:
        errors.append(f"အများဆုံး လောင်းကြေးမှာ {MAX_STAKE:,} ကျပ် ဖြစ်ပါသည်။")

    if mode == "SINGLE":
        if len(legs) != 1:
            errors.append("ဘော်ဒီအတွက် ၁ သင်းသာ ရွေးချယ်ပါ။")
    else:
        if not (MIN_MIX_LEGS <= len(legs) <= MAX_MIX_LEGS):
            errors.append(f"မောင်းအတွက် {MIN_MIX_LEGS} သင်းမှ {MAX_MIX_LEGS} သင်းအတွင်း ရွေးချယ်ရပါမည်။")
        has_hdp = any(leg["market"] == "HDP" for leg in legs)
        if not has_hdp:
            errors.append("ဂိုးပေါင်း (O/U) ချည်းသာ ရွေး၍မရပါ — အနည်းဆုံး ရိုးရိုး (ဘော်ဒီ/HDP) ၁ သင်း ပါဝင်ရပါမည်။")
    return errors


def save_slip(mode: str, stake: int, legs: list[dict]):
    gross, tax, net = calc_payout(mode, stake, legs)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO slips (created_at, slip_type, stake, gross_payout, tax_amount, net_payout, legs_json, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING')
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                mode,
                stake,
                gross,
                tax,
                net,
                json.dumps(legs, ensure_ascii=False),
            ),
        )


def render_matches_tab():
    with get_conn() as conn:
        matches = [dict(r) for r in conn.execute("SELECT * FROM matches ORDER BY id DESC").fetchall()]

    leagues = ["All"] + sorted({m["league"] for m in matches})
    col_f1, col_f2 = st.columns([2, 1])
    selected_league = col_f1.selectbox("လိဂ်ရွေးရန်", leagues)
    search_q = col_f2.text_input("အသင်းရှာရန်", placeholder="ဥပမာ- Arsenal")

    filtered = [
        m
        for m in matches
        if (selected_league == "All" or m["league"] == selected_league)
        and (not search_q or search_q.lower() in m["home"].lower() or search_q.lower() in m["away"].lower())
    ]

    selected_keys = {x["key"] for x in st.session_state.legs}

    for m in filtered:
        with st.container(border=True):
            top1, top2 = st.columns([3, 1])
            top1.markdown(f"**{m['league']}** · `{m['kickoff']}` · **{m['home']} vs {m['away']}**")
            top2.caption(f"Status: {m['status']}")

            c1, c2, c3, c4 = st.columns(4)

            k_h_hdp = f"{m['id']}_HDP_HOME"
            if c1.button(
                f"HDP {m['home']} ({m['hdp_line']}) @ {m['home_hdp_odds']}",
                key=k_h_hdp,
                type="primary" if k_h_hdp in selected_keys else "secondary",
                use_container_width=True,
            ):
                toggle_leg({
                    "key": k_h_hdp,
                    "match_id": m["id"],
                    "label": f"{m['home']} vs {m['away']} - {m['home']} HDP ({m['hdp_line']})",
                    "market": "HDP",
                    "odds": m["home_hdp_odds"],
                })
                st.rerun()

            k_a_hdp = f"{m['id']}_HDP_AWAY"
            if c2.button(
                f"HDP {m['away']} @ {m['away_hdp_odds']}",
                key=k_a_hdp,
                type="primary" if k_a_hdp in selected_keys else "secondary",
                use_container_width=True,
            ):
                toggle_leg({
                    "key": k_a_hdp,
                    "match_id": m["id"],
                    "label": f"{m['home']} vs {m['away']} - {m['away']} HDP ({m['hdp_line']})",
                    "market": "HDP",
                    "odds": m["away_hdp_odds"],
                })
                st.rerun()

            k_over = f"{m['id']}_OU_OVER"
            if c3.button(
                f"Over {m['ou_line']} @ {m['over_odds']}",
                key=k_over,
                type="primary" if k_over in selected_keys else "secondary",
                use_container_width=True,
            ):
                toggle_leg({
                    "key": k_over,
                    "match_id": m["id"],
                    "label": f"{m['home']} vs {m['away']} - Over {m['ou_line']}",
                    "market": "OU",
                    "odds": m["over_odds"],
                })
                st.rerun()

            k_under = f"{m['id']}_OU_UNDER"
            if c4.button(
                f"Under {m['ou_line']} @ {m['under_odds']}",
                key=k_under,
                type="primary" if k_under in selected_keys else "secondary",
                use_container_width=True,
            ):
                toggle_leg({
                    "key": k_under,
                    "match_id": m["id"],
                    "label": f"{m['home']} vs {m['away']} - Under {m['ou_line']}",
                    "market": "OU",
                    "odds": m["under_odds"],
                })
                st.rerun()


def render_slip_sidebar():
    st.markdown("### 🎟️ Bet Slip")
    mode = st.radio(
        "အမျိုးအစား",
        options=["MIX", "SINGLE"],
        format_func=lambda x: "မောင်း (3–7 သင်း · အကောက် 20%)" if x == "MIX" else "ဘော်ဒီ (1 သင်း)",
        index=0 if st.session_state.slip_mode == "MIX" else 1,
    )
    if mode != st.session_state.slip_mode:
        st.session_state.slip_mode = mode
        if mode == "SINGLE" and len(st.session_state.legs) > 1:
            st.session_state.legs = st.session_state.legs[:1]
        st.rerun()

    legs = st.session_state.legs
    hdp_count = sum(1 for x in legs if x["market"] == "HDP")
    ou_count = sum(1 for x in legs if x["market"] == "OU")

    st.caption(f"ရွေးထားသော အသင်း: **{len(legs)}** | ဘော်ဒီ(HDP): **{hdp_count}** | ဂိုးပေါင်း(O/U): **{ou_count}**")

    for i, leg in enumerate(legs):
        col_l, col_r = st.columns([5, 1])
        col_l.write(f"{i+1}. {leg['label']} (`{leg['odds']}`)")
        if col_r.button("✕", key=f"rm_{leg['key']}"):
            st.session_state.legs.pop(i)
            st.rerun()

    stake = st.number_input(
        "လောင်းကြေး (MMK)",
        min_value=0,
        max_value=MAX_STAKE,
        step=5000,
        value=10000,
        help=f"Max limit: {MAX_STAKE:,} MMK",
    )

    gross, tax, net = calc_payout(mode, int(stake), legs)
    st.divider()
    st.write(f"Gross Payout: **{gross:,.0f} MMK**")
    if mode == "MIX":
        st.write(f"အကောက် (20%): **-{tax:,.0f} MMK**")
    st.write(f"ခန့်မှန်းအနိုင်ငွေ (Net): **{net:,.0f} MMK**")

    errors = validate_slip(mode, int(stake), legs)
    for err in errors:
        st.error(err)

    b1, b2 = st.columns(2)
    if b1.button("စလစ်တင်မည်", type="primary", disabled=bool(errors), use_container_width=True):
        save_slip(mode, int(stake), legs)
        st.session_state.legs = []
        st.success("စလစ်သိမ်းဆည်းပြီးပါပြီ။")
        st.rerun()
    if b2.button("ရှင်းမည်", use_container_width=True):
        st.session_state.legs = []
        st.rerun()


def render_manual_admin_tab():
    st.subheader("Manual ကြေးထည့်ရန် (No API)")
    with st.form("add_match_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        league = c1.text_input("လိဂ်", value="Premier League")
        kickoff = c2.text_input("ကန်ချိန်", value="23:00")
        home = c3.text_input("အိမ်ရှင်အသင်း")

        c4, c5, c6, c7 = st.columns(4)
        away = c4.text_input("ဧည့်သည်အသင်း")
        hdp_line = c5.text_input("ဘော်ဒီကြေး (HDP)", value="-0.5")
        home_hdp_odds = c6.number_input("အိမ်ရှင် Odds", min_value=1.01, value=1.90, step=0.01)
        away_hdp_odds = c7.number_input("ဧည့်သည် Odds", min_value=1.01, value=1.95, step=0.01)

        c8, c9, c10 = st.columns(3)
        ou_line = c8.text_input("ဂိုးပေါင်းကြေး (O/U)", value="2.5")
        over_odds = c9.number_input("Over Odds", min_value=1.01, value=1.90, step=0.01)
        under_odds = c10.number_input("Under Odds", min_value=1.01, value=1.92, step=0.01)

        submitted = st.form_submit_button("ပွဲစဉ်ထည့်မည်", type="primary")
        if submitted:
            if not home.strip() or not away.strip():
                st.error("အိမ်ရှင်နှင့် ဧည့်သည်အသင်း အမည်ထည့်ပါ။")
            else:
                with get_conn() as conn:
                    conn.execute(
                        """
                        INSERT INTO matches
                        (league, kickoff, home, away, hdp_line, home_hdp_odds, away_hdp_odds, ou_line, over_odds, under_odds)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            league.strip(),
                            kickoff.strip(),
                            home.strip(),
                            away.strip(),
                            hdp_line.strip(),
                            float(home_hdp_odds),
                            float(away_hdp_odds),
                            ou_line.strip(),
                            float(over_odds),
                            float(under_odds),
                        ),
                    )
                st.success("ပွဲစဉ် ထည့်သွင်းပြီးပါပြီ။")
                st.rerun()

    st.divider()
    st.subheader("ရှိပြီးသား ပွဲစဉ်များ ဖျက်ရန်")
    with get_conn() as conn:
        rows = [dict(r) for r in conn.execute("SELECT id, league, kickoff, home, away, hdp_line, ou_line FROM matches ORDER BY id DESC").fetchall()]
    for r in rows:
        col_a, col_b = st.columns([6, 1])
        col_a.write(f"#{r['id']} | {r['league']} ({r['kickoff']}) — **{r['home']} vs {r['away']}** | HDP: {r['hdp_line']} | O/U: {r['ou_line']}")
        if col_b.button("ဖျက်", key=f"del_m_{r['id']}"):
            with get_conn() as conn:
                conn.execute("DELETE FROM matches WHERE id = ?", (r["id"],))
            st.rerun()


def render_history_tab():
    st.subheader("စလစ်မှတ်တမ်း (History)")
    with get_conn() as conn:
        slips = [dict(r) for r in conn.execute("SELECT * FROM slips ORDER BY id DESC").fetchall()]

    if not slips:
        st.info("စလစ်မှတ်တမ်း မရှိသေးပါ။")
        return

    for s in slips:
        legs = json.loads(s["legs_json"])
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 2])
            c1.markdown(f"**Slip #{s['id']}** · `{s['slip_type']}` · Status: **`{s['status']}`**")
            c2.caption(s["created_at"])
            c3.write(f"Stake: **{s['stake']:,}** → Net: **{s['net_payout']:,.0f}**")

            for leg in legs:
                st.caption(f"• {leg['label']} ({leg['market']}) @ {leg['odds']}")

            b1, b2, b3 = st.columns(3)
            for label, status_val, btn in [
                ("WIN", "WIN", b1),
                ("LOSE", "LOSE", b2),
                ("PENDING", "PENDING", b3),
            ]:
                if btn.button(f"Mark {label}", key=f"st_{s['id']}_{status_val}", use_container_width=True):
                    with get_conn() as conn:
                        conn.execute("UPDATE slips SET status = ? WHERE id = ?", (status_val, s["id"]))
                    st.rerun()


init_db()
init_session()

st.title("⚽ 555 Mix Local (Streamlit)")
st.caption("Manual Odds · မောင်း 3–7 သင်း · အကောက် 20% · ဘော်ဒီ/HDP အနည်းဆုံး 1 သင်း · Max Limit 100,000 MMK")

with st.sidebar:
    render_slip_sidebar()

tab_matches, tab_admin, tab_history = st.tabs(["📋 ပွဲစဉ်များ", "🛠️ Manual ကြေးထည့်ရန်", "🧾 စလစ်မှတ်တမ်း"])
with tab_matches:
    render_matches_tab()
with tab_admin:
    render_manual_admin_tab()
with tab_history:
    render_history_tab()
