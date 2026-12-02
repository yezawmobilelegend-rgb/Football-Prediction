from __future__ import annotations

"""Professional Football Prediction Dashboard V8.8
(Whole-Number Myanmar Odds + Ref Tag + Handicap/Goal-Line Payout Evaluation + MMT Night-to-Morning S1+SO Filter)

Providers:
- football-data.org v4: fixtures, finished results (Matchday 1+), standings
- The Odds API v4: multi-region h2h, spreads (Asian Handicap), and totals odds
- Live Football API v1: match injuries, lineups, and match details
"""

import html
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Football Prediction Dashboard V8.8",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

UTC = timezone.utc
LOCAL_TZ = ZoneInfo("Asia/Yangon")
FOOTBALL_DATA_BASE = "https://api.football-data.org/v4"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"
LIVE_FOOTBALL_API_BASE = "https://live-football-api.com/api/v1"
REQUEST_TIMEOUT = 18
MODEL_VERSION = "elo-dixon-coles-v8.8-whole-mm-odds-ref-s1so"
DIXON_COLES_RHO = -0.05
HOME_ELO_ADVANTAGE = 50.0
DEFAULT_ATTACK_POWER = 0.65
DEFAULT_CALIBRATION_SHRINK = 0.22
DEFAULT_SEASON_YEAR = 2026
MAX_GOALS = 8

SESSION_OPTIONS: List[Tuple[str, Optional[int], str]] = [
    ("All Upcoming (ပွဲအားလုံး)", None, "ရွေးချယ်ထားသော ရက်ပိုင်းအတွင်း Schedule ပွဲအားလုံး"),
    ("Mon Night + Tue Morning (တနင်္လာည + အင်္ဂါမနက်)", 0, "MMT တနင်္လာ ၁၈:၀၀+ နှင့် အင်္ဂါ ၀၀:၀၀–၁၁:၅၉"),
    ("Tue Night + Wed Morning (အင်္ဂါည + ဗုဒ္ဓဟူးမနက်)", 1, "MMT အင်္ဂါ ၁၈:၀၀+ နှင့် ဗုဒ္ဓဟူး ၀၀:၀၀–၁၁:၅၉"),
    ("Wed Night + Thu Morning (ဗုဒ္ဓဟူးည + ကြာသပတေးမနက်)", 2, "MMT ဗုဒ္ဓဟူး ၁၈:၀၀+ နှင့် ကြာသပတေး ၀၀:၀၀–၁၁:၅၉"),
    ("Thu Night + Fri Morning (ကြာသပတေးည + သောကြာမနက်)", 3, "MMT ကြာသပတေး ၁၈:၀၀+ နှင့် သောကြာ ၀၀:၀၀–၁၁:၅၉"),
    ("Fri Night + Sat Morning (သောကြာည + စနေမနက်)", 4, "MMT သောကြာ ၁၈:၀၀+ နှင့် စနေ ၀၀:၀၀–၁၁:၅၉"),
    ("Sat Night + Sun Morning (စနေည + တနင်္ဂနွေမနက်)", 5, "MMT စနေ ၁၈:၀၀+ နှင့် တနင်္ဂနွေ ၀၀:၀၀–၁၁:၅၉"),
    ("Sun Night + Mon Morning (တနင်္ဂနွေည + တနင်္လာမနက်)", 6, "MMT တနင်္ဂနွေ ၁၈:၀၀+ နှင့် တနင်္လာ ၀၀:၀၀–၁၁:၅၉"),
]

TEAM_ALIASES: Dict[str, str] = {
    "arsenal": "arsenal",
    "arsenalfc": "arsenal",
    "liverpool": "liverpool",
    "liverpoolfc": "liverpool",
    "chelsea": "chelsea",
    "chelseafc": "chelsea",
    "manchestercity": "mancity",
    "mancity": "mancity",
    "manchesterunited": "manutd",
    "manutd": "manutd",
    "tottenhamhotspur": "tottenham",
    "spurs": "tottenham",
    "tottenham": "tottenham",
    "wolverhamptonwanderers": "wolves",
    "wolves": "wolves",
    "brightonandhovealbion": "brighton",
    "brighton": "brighton",
    "westhamunited": "westham",
    "westham": "westham",
    "newcastleunited": "newcastle",
    "newcastle": "newcastle",
    "nottinghamforest": "nottinghamforest",
    "nottmforest": "nottinghamforest",
    "leicestercity": "leicester",
    "leicester": "leicester",
    "astonvilla": "astonvilla",
    "everton": "everton",
    "fulham": "fulham",
    "brentford": "brentford",
    "crystalpalace": "crystalpalace",
    "bournemouth": "bournemouth",
    "afcbournemouth": "bournemouth",
    "ipswichtown": "ipswich",
    "ipswich": "ipswich",
    "southampton": "southampton",
    "coventrycity": "coventry",
    "coventry": "coventry",
    "realmadrid": "realmadrid",
    "realmadridef": "realmadrid",
    "barcelona": "barcelona",
    "fcbarcelona": "barcelona",
    "atleticomadrid": "atleticomadrid",
    "atleticodemadrid": "atleticomadrid",
    "athleticbilbao": "athleticclub",
    "athleticclub": "athleticclub",
    "realbetis": "betis",
    "betis": "betis",
    "realsociedad": "sociedad",
    "sociedad": "sociedad",
    "villarreal": "villarreal",
    "sevilla": "sevilla",
    "girona": "girona",
    "valencia": "valencia",
    "1fckoln": "koln",
    "fckoln": "koln",
    "koln": "koln",
    "cologne": "koln",
    "fccologne": "koln",
    "1fccologne": "koln",
    "fcbayernmunchen": "bayernmunich",
    "bayernmunchen": "bayernmunich",
    "fcbayernmunich": "bayernmunich",
    "bayernmunich": "bayernmunich",
    "bayern": "bayernmunich",
    "borussiamonchengladbach": "monchengladbach",
    "monchengladbach": "monchengladbach",
    "gladbach": "monchengladbach",
    "bvb": "borussiadortmund",
    "borussiadortmund": "borussiadortmund",
    "dortmund": "borussiadortmund",
    "rbleipzig": "leipzig",
    "rasenballsportleipzig": "leipzig",
    "leipzig": "leipzig",
    "bayer04leverkusen": "bayerleverkusen",
    "bayerleverkusen": "bayerleverkusen",
    "leverkusen": "bayerleverkusen",
    "tsg1899hoffenheim": "hoffenheim",
    "tsghoffenheim": "hoffenheim",
    "hoffenheim": "hoffenheim",
    "vfbstuttgart": "stuttgart",
    "stuttgart": "stuttgart",
    "vflwolfsburg": "wolfsburg",
    "wolfsburg": "wolfsburg",
    "svwerderbremen": "werderbremen",
    "werderbremen": "werderbremen",
    "1fsvmainz05": "mainz05",
    "mainz05": "mainz05",
    "mainz": "mainz05",
    "fcaugsburg": "augsburg",
    "augsburg": "augsburg",
    "1fcunionberlin": "unionberlin",
    "unionberlin": "unionberlin",
    "fcschalke04": "schalke04",
    "schalke04": "schalke04",
    "schalke": "schalke04",
    "hamburgersv": "hamburg",
    "hamburger": "hamburg",
    "hamburg": "hamburg",
    "intermilan": "inter",
    "internazionale": "inter",
    "inter": "inter",
    "acmilan": "milan",
    "milan": "milan",
    "asroma": "roma",
    "roma": "roma",
    "sscnapoli": "napoli",
    "napoli": "napoli",
    "juventus": "juventus",
    "lazio": "lazio",
    "sslazio": "lazio",
    "atalanta": "atalanta",
    "atalantabc": "atalanta",
    "fiorentina": "fiorentina",
    "acffiorentina": "fiorentina",
    "bologna": "bologna",
    "bolognafc1909": "bologna",
    "uslecce": "lecce",
    "lecce": "lecce",
    "torino": "torino",
    "torinofc": "torino",
    "udinese": "udinese",
    "udinesecalcio": "udinese",
    "genoa": "genoa",
    "genoacfc": "genoa",
    "cagliari": "cagliari",
    "cagliaricalcio": "cagliari",
    "hellasverona": "verona",
    "verona": "verona",
    "parma": "parma",
    "parmacalcio1913": "parma",
    "como": "como",
    "como1907": "como",
    "venezia": "venezia",
    "veneziafc": "venezia",
    "empoli": "empoli",
    "empolifc": "empoli",
    "monza": "monza",
    "acmonza": "monza",
    "parissaintgermain": "psg",
    "psg": "psg",
    "olympiquelyonnais": "lyon",
    "olympiquelyon": "lyon",
    "lyon": "lyon",
    "olympiquedemarseille": "marseille",
    "marseille": "marseille",
    "asmonaco": "monaco",
    "monaco": "monaco",
    "lille": "lille",
    "losc": "lille",
    "nice": "nice",
    "lens": "lens",
}

LEAGUES: Dict[str, Dict[str, Any]] = {
    "England Premier League": {"football_data": "PL", "odds": "soccer_epl", "lfa_league": "premier-league"},
    "Spain LaLiga": {"football_data": "PD", "odds": "soccer_spain_la_liga", "lfa_league": "la-liga"},
    "Germany Bundesliga": {"football_data": "BL1", "odds": "soccer_germany_bundesliga", "lfa_league": "bundesliga"},
    "Italy Serie A": {"football_data": "SA", "odds": "soccer_italy_serie_a", "lfa_league": "serie-a"},
    "France Ligue 1": {"football_data": "FL1", "odds": "soccer_france_ligue_one", "lfa_league": "ligue-1"},
    "UEFA Champions League": {"football_data": "CL", "odds": "soccer_uefa_champs_league", "lfa_league": "champions-league"},
    "UEFA Europa League": {"football_data": "EL", "odds": "soccer_uefa_europa_league", "lfa_league": "europa-league"},
}


# -----------------------------
# Generic helpers
# -----------------------------


def safe_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value or "")


def utc_now() -> datetime:
    return datetime.now(UTC)


def parse_datetime(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except (TypeError, ValueError):
        return None


def local_datetime(value: Any) -> str:
    parsed = parse_datetime(value)
    return parsed.astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M MMT") if parsed else "—"


def matches_night_to_morning_session(utc_val: Any, start_weekday: Optional[int]) -> bool:
    """Check if kickoff falls in MMT Day d night (hour >= 18) or Day (d+1)%7 morning (hour < 12)."""
    if start_weekday is None:
        return True
    parsed = parse_datetime(utc_val)
    if not parsed:
        return False
    mmt = parsed.astimezone(LOCAL_TZ)
    next_day = (start_weekday + 1) % 7
    is_night = (mmt.weekday() == start_weekday) and (mmt.hour >= 18)
    is_morning = (mmt.weekday() == next_day) and (mmt.hour < 12)
    return is_night or is_morning


def normalize_team(name: Any) -> str:
    text = unicodedata.normalize("NFKD", str(name or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\b(fc|afc|cf|ssc|sc|us|bc|ac|as|cfc|calcio|club|1\.|04|05|1907|1909|1913)\b", " ", text)
    cleaned = re.sub(r"[^a-z0-9]", "", text)
    return TEAM_ALIASES.get(cleaned, cleaned)


def short_team_label(name: str) -> str:
    cleaned = re.sub(r"\b(FC|AFC|CF|SSC|SC|US|BC|AC|AS|CFC|Calcio|Club)\b", "", str(name or ""), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or str(name or "Team")


def same_team(left: Any, right: Any) -> bool:
    a, b = normalize_team(left), normalize_team(right)
    return bool(a and b and (a == b or (len(a) >= 4 and a in b) or (len(b) >= 4 and b in a)))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def colorize_keywords(text: str) -> str:
    """Colorize Strong (green), Moderate (bright yellow), and Skip/Weak (red) words in HTML."""
    escaped = html.escape(text)
    pattern = re.compile(r"\b(Strong|Moderate|Skip|Weak|Waek|NO BET)\b", re.IGNORECASE)

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if low == "strong":
            return f'<span style="color:#16a34a;font-weight:700;">{word}</span>'
        if low == "moderate":
            return f'<span style="color:#facc15;font-weight:700;">{word}</span>'
        return f'<span style="color:#ef4444;font-weight:700;">{word}</span>'

    return pattern.sub(_replace, escaped)


def render_colored_markdown(md_text: str) -> None:
    """Render markdown lines with colored Strong/Moderate/Skip/Weak keywords."""
    html_lines: List[str] = []
    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            html_lines.append("<div style='height:6px;'></div>")
            continue
        if line.startswith("### "):
            content = colorize_keywords(line[4:])
            html_lines.append(f"<h3 style='margin:8px 0 6px 0;'>{content}</h3>")
        elif line.startswith("#### "):
            content = colorize_keywords(line[5:])
            html_lines.append(f"<h4 style='margin:6px 0 4px 0;'>{content}</h4>")
        elif line.startswith("* "):
            content = colorize_keywords(line[2:])
            html_lines.append(f"<div style='margin-left:18px;margin-bottom:4px;'>• {content}</div>")
        else:
            content = colorize_keywords(line)
            html_lines.append(f"<div style='margin-bottom:4px;'>{content}</div>")

    st.markdown(
        "<div style='line-height:1.55;font-size:0.98rem;'>" + "".join(html_lines) + "</div>",
        unsafe_allow_html=True,
    )


def render_html_table(headers: List[str], rows: List[List[str]]) -> None:
    """Render a clean styled HTML table so Strong/Moderate/Skip/Weak colors display properly."""
    th_html = "".join(
        f"<th style='text-align:left;padding:8px 10px;border-bottom:1px solid #374151;font-weight:700;'>{html.escape(h)}</th>"
        for h in headers
    )
    body_html_parts: List[str] = []
    for r in rows:
        tds = []
        for cell in r:
            colored_cell = colorize_keywords(str(cell))
            tds.append(
                f"<td style='padding:7px 10px;border-bottom:1px solid rgba(156,163,175,0.2);'>{colored_cell}</td>"
            )
        body_html_parts.append("<tr>" + "".join(tds) + "</tr>")

    table_html = (
        "<div style='overflow-x:auto;border:1px solid rgba(156,163,175,0.25);border-radius:8px;margin-bottom:10px;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.92rem;'>"
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(body_html_parts)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def error_message(response: requests.Response) -> str:
    messages = {
        401: "API key is invalid or missing.",
        403: "API key does not have permission for this resource.",
        404: "API endpoint or competition was not found.",
        429: "Provider rate limit or quota reached. Wait or check your plan.",
    }
    try:
        detail = response.json()
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("errors") or detail.get("error")
        else:
            detail = None
    except ValueError:
        detail = None
    base = messages.get(response.status_code, f"HTTP {response.status_code}")
    return f"{base} {detail}" if detail else base


def http_json(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Any], Optional[str], Dict[str, str]]:
    try:
        response = requests.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
        response_headers = {k.lower(): v for k, v in response.headers.items()}
        if response.status_code != 200:
            return None, error_message(response), response_headers
        return response.json(), None, response_headers
    except requests.Timeout:
        return None, "API request timed out.", {}
    except (requests.RequestException, ValueError):
        return None, "Network connection error while reaching API host.", {}


# -----------------------------
# Whole-Number Myanmar Odds + Ref Tag Helpers
# -----------------------------


def format_whole_line(whole_line: int) -> str:
    return str(max(0, int(round(whole_line))))


def format_ref_line(raw_line: float) -> str:
    val = abs(float(raw_line))
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def decimal_odds_to_myanmar_juice(decimal_odds: float) -> int:
    """Convert decimal odds (around 2.00 even) into Myanmar juice (-95 to +95, rounded to nearest 5)."""
    odds = clamp(float(decimal_odds), 1.05, 3.50)
    raw_juice = (odds - 2.0) * 100.0
    rounded = int(round(raw_juice / 5.0) * 5)
    return int(clamp(rounded, -95, 95))


def adjust_juice_for_whole_line(base_juice: int, raw_line: float, whole_line: int) -> int:
    """Adjust juice when rounding fractional/half lines to whole numbers (approx ±50 per 0.5 line)."""
    line_diff = float(raw_line) - float(whole_line)
    # If raw_line > whole_line (e.g. 2.5 -> 2), threshold lowered -> harder to lose / easier to push -> juice shifts more negative.
    # If raw_line < whole_line (e.g. 2.5 -> 3), threshold raised -> harder to win -> juice shifts more positive/adjusted.
    juice_shift = round((line_diff * 100.0) / 5.0) * 5
    adjusted = int(base_juice) - int(juice_shift)
    return int(clamp(adjusted, -95, 95))


def format_myanmar_odds_token(whole_line: int, juice: int) -> str:
    line_str = format_whole_line(whole_line)
    if juice == 0:
        return f"{line_str}=0"
    sign = "+" if juice > 0 else "-"
    return f"{line_str}{sign}{abs(juice)}"


def format_whole_odds_with_ref(
    prefix_label: str,
    whole_line: int,
    juice: int,
    raw_line: float,
    ref_prefix: str = "",
    is_est: bool = False,
) -> str:
    token = format_myanmar_odds_token(whole_line, juice)
    ref_str = f"{ref_prefix}{format_ref_line(raw_line)}"
    est_suffix = " (Est.)" if is_est else ""
    if prefix_label:
        return f"{prefix_label} {token} (Ref: {ref_str}){est_suffix}"
    return f"{token} (Ref: {ref_str}){est_suffix}"


def evaluate_asian_handicap_payout(goal_diff_for_fav: float, fav_handicap_whole: int, juice: int) -> float:
    """Evaluate whole-number Myanmar / Asian handicap payout in % (-100 to +100) for the favorite team."""
    net = float(goal_diff_for_fav) - float(fav_handicap_whole)
    if net >= 0.5 - 1e-9:
        return 100.0
    if abs(net) < 1e-6:
        return float(juice)
    return -100.0


def evaluate_totals_payout(total_goals: float, goal_line_whole: int, juice: int, side: str = "over") -> float:
    """Evaluate whole-number Myanmar / Asian totals payout in % (-100 to +100) for Over or Under."""
    diff = (float(total_goals) - float(goal_line_whole)) if side == "over" else (float(goal_line_whole) - float(total_goals))
    if diff >= 0.5 - 1e-9:
        return 100.0
    if abs(diff) < 1e-6:
        return float(juice)
    return -100.0


def derive_model_myanmar_lines(
    matrix: np.ndarray,
    home_name: str,
    away_name: str,
    expected_gd: float,
    expected_total_goals: float,
) -> Dict[str, Any]:
    """Derive Whole-Number Model Implied Myanmar Body Line & Goal Line with Ref lines."""
    fav_side = "home" if expected_gd >= 0 else "away"
    fav_team = home_name if fav_side == "home" else away_name
    fav_short = short_team_label(fav_team)

    raw_body_line = round(abs(expected_gd) * 2.0) / 2.0
    raw_body_line = clamp(raw_body_line, 0.0, 4.0)
    best_body_line = int(round(raw_body_line))
    best_body_line = int(clamp(best_body_line, 0, 4))

    win_eq = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            gd_fav = (i - j) if fav_side == "home" else (j - i)
            if (gd_fav - best_body_line) >= 0.5 - 1e-9:
                win_eq += prob
    fair_body_p = clamp(win_eq, 0.15, 0.85)
    raw_body_juice = decimal_odds_to_myanmar_juice(1.0 / fair_body_p)
    best_body_juice = adjust_juice_for_whole_line(raw_body_juice, raw_body_line, best_body_line)

    body_token = format_myanmar_odds_token(best_body_line, best_body_juice)
    body_display = format_whole_odds_with_ref(
        prefix_label=fav_short,
        whole_line=best_body_line,
        juice=best_body_juice,
        raw_line=raw_body_line,
        ref_prefix="",
        is_est=False,
    )

    raw_goal_line = round(expected_total_goals * 2.0) / 2.0
    raw_goal_line = clamp(raw_goal_line, 1.0, 5.0)
    best_goal_line = int(round(raw_goal_line))
    best_goal_line = int(clamp(best_goal_line, 1, 5))

    over_eq = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            if ((i + j) - best_goal_line) >= 0.5 - 1e-9:
                over_eq += prob
    fair_goal_p = clamp(over_eq, 0.15, 0.85)
    raw_goal_juice = decimal_odds_to_myanmar_juice(1.0 / fair_goal_p)
    best_goal_juice = adjust_juice_for_whole_line(raw_goal_juice, raw_goal_line, best_goal_line)

    goal_token = format_myanmar_odds_token(best_goal_line, best_goal_juice)
    goal_display = format_whole_odds_with_ref(
        prefix_label="ဂိုးပေါင်း",
        whole_line=best_goal_line,
        juice=best_goal_juice,
        raw_line=raw_goal_line,
        ref_prefix="O/U ",
        is_est=False,
    )

    return {
        "source": "Model (Est.)",
        "fav_side": fav_side,
        "fav_team": fav_team,
        "fav_short": fav_short,
        "raw_body_line": raw_body_line,
        "body_line": best_body_line,
        "body_juice": best_body_juice,
        "body_token": body_token,
        "body_display": body_display,
        "raw_goal_line": raw_goal_line,
        "goal_line": best_goal_line,
        "goal_juice": best_goal_juice,
        "goal_token": goal_token,
        "goal_display": goal_display,
    }


def compute_matrix_handicap_fit(
    matrix: np.ndarray,
    fav_side: str,
    body_line: int,
    body_juice: int,
) -> Dict[str, float]:
    """Compute win/profit probability (+0.1 to +100) and expected payout % from score matrix."""
    profit_prob = 0.0
    loss_prob = 0.0
    push_prob = 0.0
    exp_payout = 0.0

    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            gd_fav = (i - j) if fav_side == "home" else (j - i)
            payout = evaluate_asian_handicap_payout(gd_fav, body_line, body_juice)
            exp_payout += prob * payout
            if payout >= 0.1:
                profit_prob += prob
            elif payout <= -0.1:
                loss_prob += prob
            else:
                push_prob += prob

    return {
        "profit_prob": profit_prob,
        "loss_prob": loss_prob,
        "push_prob": push_prob,
        "expected_payout": exp_payout,
    }


def compute_matrix_totals_fit(
    matrix: np.ndarray,
    goal_line: int,
    goal_juice: int,
    side: str = "over",
) -> Dict[str, float]:
    """Compute win/profit probability (+0.1 to +100) and expected payout % for Over/Under goal line."""
    profit_prob = 0.0
    loss_prob = 0.0
    push_prob = 0.0
    exp_payout = 0.0

    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            payout = evaluate_totals_payout(float(i + j), goal_line, goal_juice, side=side)
            exp_payout += prob * payout
            if payout >= 0.1:
                profit_prob += prob
            elif payout <= -0.1:
                loss_prob += prob
            else:
                push_prob += prob

    return {
        "profit_prob": profit_prob,
        "loss_prob": loss_prob,
        "push_prob": push_prob,
        "expected_payout": exp_payout,
    }


# -----------------------------
# Provider 1: football-data.org v4
# -----------------------------


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fixtures(competition_code: str, api_key: str, date_from: str, date_to: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not api_key:
        return [], "Football-data.org API key is not configured."
    payload, error, _ = http_json(
        f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"dateFrom": date_from, "dateTo": date_to},
    )
    if error:
        return [], error
    return (payload or {}).get("matches", []), None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_finished_matches(
    competition_code: str,
    api_key: str,
    season_year: int = DEFAULT_SEASON_YEAR,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Fetch all FINISHED matches starting from Matchday 1 of the target season."""
    if not api_key:
        return [], "Football-data.org API key is not configured."
    payload, error, _ = http_json(
        f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"season": season_year, "status": "FINISHED"},
    )
    if error:
        return [], error
    matches = (payload or {}).get("matches", [])
    finished = [
        m for m in matches
        if m.get("status") == "FINISHED" and (m.get("matchday") or 1) >= 1
    ]
    return sorted(finished, key=lambda m: (m.get("matchday") or 0, m.get("utcDate", ""))), None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_standings(competition_code: str, api_key: str) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    if not api_key:
        return {}, "Football-data.org API key is not configured."
    payload, error, _ = http_json(
        f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/standings",
        headers={"X-Auth-Token": api_key},
    )
    if error:
        return {}, error
    standings: Dict[str, Dict[str, Any]] = {}
    for block in (payload or {}).get("standings", []):
        if block.get("type") != "TOTAL":
            continue
        for row in block.get("table", []):
            name = row.get("team", {}).get("name")
            if name:
                standings[normalize_team(name)] = {
                    "name": name,
                    "position": row.get("position", 0),
                    "points": row.get("points", 0),
                    "played": row.get("playedGames", 0),
                    "goal_difference": row.get("goalDifference", 0),
                    "goals_for": row.get("goalsFor", 0),
                    "goals_against": row.get("goalsAgainst", 0),
                }
    return standings, None


def fixture_window(days_ahead: int = 7) -> Tuple[str, str, datetime, datetime]:
    now = utc_now()
    start = now - timedelta(hours=12)
    end = now + timedelta(days=days_ahead)
    return start.date().isoformat(), (end.date() + timedelta(days=1)).isoformat(), start, end


def upcoming_only(matches: Iterable[Dict[str, Any]], start: datetime, end: datetime) -> List[Dict[str, Any]]:
    found = []
    for match in matches:
        kickoff = parse_datetime(match.get("utcDate"))
        if kickoff and start <= kickoff <= end and match.get("status") in {"SCHEDULED", "TIMED"}:
            found.append(match)
    return sorted(found, key=lambda m: m.get("utcDate", ""))


# -----------------------------
# Provider 2: The Odds API v4 (h2h, spreads, totals)
# -----------------------------


@st.cache_data(ttl=600, show_spinner=False)
def fetch_global_odds(sport_key: str, api_key: str, regions: str) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
    if not api_key:
        return [], "The Odds API key is not configured.", None
    base_params = {
        "regions": regions,
        "markets": "h2h,spreads,totals",
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }
    payload, error, response_headers = http_json(
        f"{ODDS_API_BASE}/sports/{sport_key}/odds",
        headers={"x-api-key": api_key},
        params=base_params,
    )
    if error and ("401" in error or "403" in error or "invalid" in error.lower()):
        query_params = dict(base_params)
        query_params["apiKey"] = api_key
        payload2, error2, response_headers2 = http_json(
            f"{ODDS_API_BASE}/sports/{sport_key}/odds",
            params=query_params,
        )
        if not error2:
            payload, error, response_headers = payload2, error2, response_headers2

    remaining = response_headers.get("x-requests-remaining")
    if error:
        return [], error, remaining
    return (payload if isinstance(payload, list) else []), None, remaining


def match_odds_event(home: str, away: str, odds_events: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for event in odds_events:
        if same_team(home, event.get("home_team")) and same_team(away, event.get("away_team")):
            return event
    return None


def _outcome_side(name: str, home: str, away: str) -> Optional[str]:
    value = str(name or "").strip().lower()
    if value in {"draw", "tie"}:
        return "draw"
    if same_team(name, home):
        return "home"
    if same_team(name, away):
        return "away"
    return None


def parse_global_odds(event: Optional[Dict[str, Any]], home: str, away: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "h2h_best": {},
        "h2h_market_probability": {},
        "totals25_best": {},
        "totals25_market_probability": {},
        "spread_samples": [],
        "total_samples": [],
        "bookmakers": 0,
        "last_update": None,
    }
    if not event:
        return result

    h2h_by_book: List[Dict[str, float]] = []
    totals_by_book: List[Dict[str, float]] = []

    for bookmaker in event.get("bookmakers", []):
        bk_title = str(bookmaker.get("title") or bookmaker.get("key") or "Bookmaker")
        book_h2h: Dict[str, float] = {}
        book_total: Dict[str, float] = {}
        result["last_update"] = bookmaker.get("last_update") or result["last_update"]

        for market in bookmaker.get("markets", []):
            key = str(market.get("key", "")).lower()
            outcomes = market.get("outcomes", [])
            if key == "h2h":
                for outcome in outcomes:
                    side = _outcome_side(outcome.get("name"), home, away)
                    price = safe_float(outcome.get("price"))
                    if side and price and price > 1:
                        result["h2h_best"][side] = max(result["h2h_best"].get(side, 0), price)
                        book_h2h[side] = 1.0 / price

            elif key == "spreads":
                for outcome in outcomes:
                    side = _outcome_side(outcome.get("name"), home, away)
                    point = safe_float(outcome.get("point"))
                    price = safe_float(outcome.get("price"))
                    if side in {"home", "away"} and point is not None and price and price > 1:
                        result["spread_samples"].append({
                            "bookmaker": bk_title,
                            "side": side,
                            "point": float(point),
                            "price": float(price),
                        })

            elif key == "totals":
                by_point: Dict[float, Dict[str, float]] = {}
                for outcome in outcomes:
                    point = safe_float(outcome.get("point"))
                    price = safe_float(outcome.get("price"))
                    name = str(outcome.get("name", "")).lower()
                    side = "over" if "over" in name else "under" if "under" in name else None
                    if point is not None and side and price and price > 1:
                        by_point.setdefault(float(point), {})[side] = float(price)
                        if point == 2.5:
                            result["totals25_best"][side] = max(result["totals25_best"].get(side, 0), price)
                            book_total[side] = 1.0 / price
                for pt, sides in by_point.items():
                    if "over" in sides:
                        result["total_samples"].append({
                            "bookmaker": bk_title,
                            "point": pt,
                            "over_price": sides["over"],
                            "under_price": sides.get("under"),
                        })

        if len(book_h2h) >= 2:
            overround = sum(book_h2h.values())
            if overround:
                h2h_by_book.append({k: v / overround for k, v in book_h2h.items()})
        if len(book_total) == 2:
            overround = sum(book_total.values())
            if overround:
                totals_by_book.append({k: v / overround for k, v in book_total.items()})

    result["bookmakers"] = len(event.get("bookmakers", []))
    for key in ("home", "draw", "away"):
        values = [book[key] for book in h2h_by_book if key in book]
        if values:
            result["h2h_market_probability"][key] = float(np.mean(values))
    for key in ("over", "under"):
        values = [book[key] for book in totals_by_book if key in book]
        if values:
            result["totals25_market_probability"][key] = float(np.mean(values))
    return result


def resolve_myanmar_odds_bundle(
    odds_parsed: Dict[str, Any],
    model: Dict[str, Any],
    home_name: str,
    away_name: str,
    odds_fetched: bool,
) -> Dict[str, Any]:
    """Build Whole-Number Myanmar Body Line & Goal Line with (Ref: ...) tags."""
    est = model["implied_myanmar"]
    body_source = "Model (Est.)"
    fav_side = est["fav_side"]
    fav_team = est["fav_team"]
    fav_short = est["fav_short"]
    raw_body_line = float(est["raw_body_line"])
    body_line = int(est["body_line"])
    body_juice = int(est["body_juice"])
    body_token = est["body_token"]
    body_display = format_whole_odds_with_ref(
        prefix_label=fav_short,
        whole_line=body_line,
        juice=body_juice,
        raw_line=raw_body_line,
        ref_prefix="",
        is_est=True,
    )
    body_bookmakers = 0

    spread_samples = odds_parsed.get("spread_samples") or [] if odds_fetched else []
    if spread_samples:
        fav_samples = [s for s in spread_samples if s["point"] <= 0]
        if not fav_samples:
            fav_samples = spread_samples
        grouped: Dict[Tuple[str, float], List[float]] = {}
        for s in fav_samples:
            key = (s["side"], round(abs(s["point"]), 2))
            grouped.setdefault(key, []).append(float(s["price"]))
        best_key, prices = max(grouped.items(), key=lambda kv: (len(kv[1]), -abs(np.mean(kv[1]) - 1.95)))
        fav_side = best_key[0]
        raw_body_line = best_key[1]
        body_line = int(clamp(round(raw_body_line), 0, 5))
        avg_price = float(np.mean(prices))
        raw_juice = decimal_odds_to_myanmar_juice(avg_price)
        body_juice = adjust_juice_for_whole_line(raw_juice, raw_body_line, body_line)
        body_token = format_myanmar_odds_token(body_line, body_juice)
        fav_team = home_name if fav_side == "home" else away_name
        fav_short = short_team_label(fav_team)
        body_display = format_whole_odds_with_ref(
            prefix_label=fav_short,
            whole_line=body_line,
            juice=body_juice,
            raw_line=raw_body_line,
            ref_prefix="",
            is_est=False,
        )
        body_source = "The Odds API (Spreads)"
        body_bookmakers = len(prices)

    goal_source = "Model (Est.)"
    raw_goal_line = float(est["raw_goal_line"])
    goal_line = int(est["goal_line"])
    goal_juice = int(est["goal_juice"])
    goal_token = est["goal_token"]
    goal_display = format_whole_odds_with_ref(
        prefix_label="ဂိုးပေါင်း",
        whole_line=goal_line,
        juice=goal_juice,
        raw_line=raw_goal_line,
        ref_prefix="O/U ",
        is_est=True,
    )
    goal_bookmakers = 0

    total_samples = odds_parsed.get("total_samples") or [] if odds_fetched else []
    if total_samples:
        grouped_tot: Dict[float, List[float]] = {}
        for s in total_samples:
            pt = round(float(s["point"]), 2)
            grouped_tot.setdefault(pt, []).append(float(s["over_price"]))
        best_pt, over_prices = max(grouped_tot.items(), key=lambda kv: (len(kv[1]), -abs(np.mean(kv[1]) - 1.95)))
        raw_goal_line = best_pt
        goal_line = int(clamp(round(raw_goal_line), 1, 6))
        avg_over = float(np.mean(over_prices))
        raw_g_juice = decimal_odds_to_myanmar_juice(avg_over)
        goal_juice = adjust_juice_for_whole_line(raw_g_juice, raw_goal_line, goal_line)
        goal_token = format_myanmar_odds_token(goal_line, goal_juice)
        goal_display = format_whole_odds_with_ref(
            prefix_label="ဂိုးပေါင်း",
            whole_line=goal_line,
            juice=goal_juice,
            raw_line=raw_goal_line,
            ref_prefix="O/U ",
            is_est=False,
        )
        goal_source = "The Odds API (Totals)"
        goal_bookmakers = len(over_prices)

    matrix = model["score_matrix"]
    body_fit = compute_matrix_handicap_fit(matrix, fav_side=fav_side, body_line=body_line, body_juice=body_juice)
    ou_side = "over" if model["probabilities"]["over25"] >= model["probabilities"]["under25"] else "under"
    goal_fit = compute_matrix_totals_fit(matrix, goal_line=goal_line, goal_juice=goal_juice, side=ou_side)

    return {
        "body_source": body_source,
        "fav_side": fav_side,
        "fav_team": fav_team,
        "fav_short": fav_short,
        "raw_body_line": raw_body_line,
        "body_line": body_line,
        "body_juice": body_juice,
        "body_token": body_token,
        "body_display": body_display,
        "body_bookmakers": body_bookmakers,
        "body_fit": body_fit,
        "goal_source": goal_source,
        "raw_goal_line": raw_goal_line,
        "goal_line": goal_line,
        "goal_juice": goal_juice,
        "goal_token": goal_token,
        "goal_display": goal_display,
        "goal_bookmakers": goal_bookmakers,
        "goal_fit": goal_fit,
        "ou_side": ou_side,
        "est": est,
    }


def build_value_bets(model: Dict[str, Any], odds: Dict[str, Any]) -> List[Dict[str, Any]]:
    p = model["probabilities"]
    rows: List[Dict[str, Any]] = []
    candidates = [
        ("Home win", "home", p["home_win"], odds["h2h_best"].get("home"), odds["h2h_market_probability"].get("home")),
        ("Draw", "draw", p["draw"], odds["h2h_best"].get("draw"), odds["h2h_market_probability"].get("draw")),
        ("Away win", "away", p["away_win"], odds["h2h_best"].get("away"), odds["h2h_market_probability"].get("away")),
        ("Over 2.5 goals", "over25", p["over25"], odds["totals25_best"].get("over"), odds["totals25_market_probability"].get("over")),
        ("Under 2.5 goals", "under25", p["under25"], odds["totals25_best"].get("under"), odds["totals25_market_probability"].get("under")),
    ]
    for label, key, model_probability, best_odds, market_probability in candidates:
        if best_odds is None or best_odds <= 1:
            continue
        rows.append({
            "Market": label,
            "key": key,
            "Best odds": best_odds,
            "Model probability": model_probability,
            "No-vig market probability": market_probability,
            "Edge": (model_probability - market_probability) if market_probability is not None else None,
            "Expected value": model_probability * best_odds - 1.0,
        })
    return rows


# -----------------------------
# Provider 3: Live Football API v1 team news (UTC Multi-Day Lookup)
# -----------------------------


def live_football_get(
    api_key: str,
    endpoint: str,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Any], Optional[str]]:
    if not api_key:
        return None, "Live Football API key is not configured."
    query_params = dict(params or {})
    query_params["api_key"] = api_key
    clean_ep = endpoint.lstrip("/")
    payload, err, _ = http_json(
        f"{LIVE_FOOTBALL_API_BASE}/{clean_ep}",
        headers={"Accept": "application/json"},
        params=query_params,
    )
    if err:
        return None, err
    if isinstance(payload, dict) and payload.get("error"):
        return None, str(payload["error"])
    return payload, None


def _extract_items(payload: Any, keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for k in keys:
            val = payload.get(k)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
            if isinstance(val, dict):
                return [val]
        data = payload.get("data")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for k in keys:
                val = data.get(k)
                if isinstance(val, list):
                    return [x for x in val if isinstance(x, dict)]
    return []


def _extract_fixture_teams(item: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    teams_obj = item.get("teams") if isinstance(item.get("teams"), dict) else {}
    h_obj = item.get("home_team") if isinstance(item.get("home_team"), dict) else (
        item.get("home") if isinstance(item.get("home"), dict) else (
            teams_obj.get("home") if isinstance(teams_obj.get("home"), dict) else {}
        )
    )
    a_obj = item.get("away_team") if isinstance(item.get("away_team"), dict) else (
        item.get("away") if isinstance(item.get("away"), dict) else (
            teams_obj.get("away") if isinstance(teams_obj.get("away"), dict) else {}
        )
    )

    f_home = (
        h_obj.get("name")
        or h_obj.get("team_name")
        or (item.get("home_team") if isinstance(item.get("home_team"), str) else None)
        or (item.get("home") if isinstance(item.get("home"), str) else None)
        or item.get("home_name")
        or item.get("homeTeam")
    )
    f_away = (
        a_obj.get("name")
        or a_obj.get("team_name")
        or (item.get("away_team") if isinstance(item.get("away_team"), str) else None)
        or (item.get("away") if isinstance(item.get("away"), str) else None)
        or item.get("away_name")
        or item.get("awayTeam")
    )
    return f_home, f_away


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_football_team_news(
    api_key: str,
    league_slug: str,
    utc_date_str: str,
    local_date_str: str,
    home_name: str,
    away_name: str,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "match_id": None,
        "matched_date": None,
        "fixture": {},
        "injuries": [],
        "lineups": [],
        "statistics": [],
        "errors": [],
    }
    if not api_key:
        result["errors"].append("Live Football API key is not configured.")
        return result

    candidate_dates: List[str] = []
    for d in (utc_date_str, local_date_str):
        if d and d not in candidate_dates:
            candidate_dates.append(d)
    try:
        base_dt = datetime.fromisoformat(utc_date_str).date()
        for delta in (-1, 1):
            d_alt = (base_dt + timedelta(days=delta)).isoformat()
            if d_alt not in candidate_dates:
                candidate_dates.append(d_alt)
    except ValueError:
        pass

    matched_fixture: Dict[str, Any] = {}
    matched_date_used: Optional[str] = None
    last_lookup_err: Optional[str] = None

    for c_date in candidate_dates:
        for query_params in (
            {"date": c_date, "lang": "en"},
            {"date": c_date, "league": league_slug, "lang": "en"},
        ):
            matches_payload, matches_err = live_football_get(
                api_key,
                endpoint="matches",
                params=query_params,
            )
            if matches_err:
                last_lookup_err = matches_err
                continue

            for item in _extract_items(matches_payload, ("matches", "fixtures", "events", "results")):
                f_home, f_away = _extract_fixture_teams(item)
                if same_team(home_name, f_home) and same_team(away_name, f_away):
                    matched_fixture = item
                    matched_date_used = c_date
                    break
            if matched_fixture:
                break
        if matched_fixture:
            break

    result["fixture"] = matched_fixture
    result["matched_date"] = matched_date_used
    match_id = (
        matched_fixture.get("id")
        or matched_fixture.get("match_id")
        or matched_fixture.get("fixture_id")
    )
    result["match_id"] = match_id

    if not match_id:
        err_hint = f" ({last_lookup_err})" if last_lookup_err else ""
        result["errors"].append(
            f"UTC {utc_date_str} / MMT {local_date_str} ဝန်းကျင်တွင် Live Football API ၌ `{home_name} vs {away_name}` အတွက် match_id မတွေ့ရှိသေးပါ{err_hint}။"
        )
        return result

    detail_params: Dict[str, Any] = {"match_id": match_id, "lang": "en"}

    inj_payload, inj_err = live_football_get(api_key, endpoint="injuries", params=detail_params)
    if inj_err:
        result["errors"].append(f"Injuries: {inj_err}")
    else:
        result["injuries"] = _extract_items(inj_payload, ("injuries", "sidelined", "absences"))

    lineup_payload, lineup_err = live_football_get(api_key, endpoint="lineups", params=detail_params)
    if lineup_err:
        result["errors"].append(f"Lineups: {lineup_err}")
    else:
        result["lineups"] = _extract_items(lineup_payload, ("lineups", "lineup", "starting_xi"))

    stats_payload, stats_err = live_football_get(api_key, endpoint="live_match_details", params=detail_params)
    if stats_err:
        result["errors"].append(f"Match details: {stats_err}")
    else:
        result["statistics"] = _extract_items(stats_payload, ("statistics", "stats", "match"))

    return result


def summarize_team_news(team_news: Dict[str, Any], home_name: str, away_name: str) -> Dict[str, Any]:
    home_injuries: List[str] = []
    away_injuries: List[str] = []
    other_injuries: List[str] = []

    for row in team_news.get("injuries", []):
        player = (
            row.get("player_name")
            or row.get("player")
            or (row.get("player", {}).get("name") if isinstance(row.get("player"), dict) else None)
            or "Unknown Player"
        )
        reason = row.get("reason") or row.get("type") or row.get("status") or "Injured/Out"
        t_name = (
            row.get("team_name")
            or row.get("team")
            or (row.get("team", {}).get("name") if isinstance(row.get("team"), dict) else "")
        )
        label = f"{player} ({reason})"
        if same_team(t_name, home_name):
            home_injuries.append(label)
        elif same_team(t_name, away_name):
            away_injuries.append(label)
        else:
            other_injuries.append(f"{t_name}: {label}".strip(": "))

    home_lineup: List[str] = []
    away_lineup: List[str] = []
    home_formation: Optional[str] = None
    away_formation: Optional[str] = None

    for row in team_news.get("lineups", []):
        t_name = (
            row.get("team_name")
            or row.get("team")
            or (row.get("team", {}).get("name") if isinstance(row.get("team"), dict) else "")
        )
        formation = row.get("formation") or row.get("system")
        players_raw = row.get("startXI") or row.get("starting_xi") or row.get("players") or row.get("lineup") or []
        names: List[str] = []
        if isinstance(players_raw, list):
            for p in players_raw:
                if isinstance(p, dict):
                    p_obj = p.get("player") if isinstance(p.get("player"), dict) else p
                    p_name = p_obj.get("name") or p_obj.get("player_name")
                    if p_name:
                        names.append(str(p_name))
                elif isinstance(p, str) and p.strip():
                    names.append(p.strip())
        elif isinstance(players_raw, str) and players_raw.strip():
            names = [x.strip() for x in players_raw.split(",") if x.strip()]

        if same_team(t_name, home_name):
            home_formation = formation or home_formation
            home_lineup.extend(names)
        elif same_team(t_name, away_name):
            away_formation = formation or away_formation
            away_lineup.extend(names)

    auto_inj_pen_h = clamp(len(home_injuries) * 0.025, 0.0, 0.20)
    auto_inj_pen_a = clamp(len(away_injuries) * 0.025, 0.0, 0.20)

    has_data = bool(
        home_injuries or away_injuries or other_injuries or home_lineup or away_lineup or team_news.get("fixture")
    )
    return {
        "has_data": has_data,
        "match_id": team_news.get("match_id"),
        "matched_date": team_news.get("matched_date"),
        "home_injuries": home_injuries,
        "away_injuries": away_injuries,
        "other_injuries": other_injuries,
        "home_lineup": home_lineup,
        "away_lineup": away_lineup,
        "home_formation": home_formation,
        "away_formation": away_formation,
        "auto_inj_pen_h": auto_inj_pen_h,
        "auto_inj_pen_a": auto_inj_pen_a,
    }


# -----------------------------
# Model: Dampened Elo + Venue xG + Dixon-Coles + Calibration
# -----------------------------


def _dixon_coles_tau(x: int, y: int, lam_x: float, lam_y: float, rho: float) -> float:
    if x == 0 and y == 0:
        return max(0.05, 1.0 + lam_x * lam_y * abs(rho))
    if x == 0 and y == 1:
        return max(0.05, 1.0 - lam_x * abs(rho))
    if x == 1 and y == 0:
        return max(0.05, 1.0 - lam_y * abs(rho))
    if x == 1 and y == 1:
        return max(0.05, 1.0 + abs(rho))
    return 1.0


def build_ratings_and_xg_stats(
    finished_matches: List[Dict[str, Any]],
    attack_power: float = DEFAULT_ATTACK_POWER,
) -> Dict[str, Any]:
    elo: Dict[str, float] = {}
    last_played: Dict[str, datetime] = {}

    home_gf: Dict[str, List[float]] = {}
    home_ga: Dict[str, List[float]] = {}
    away_gf: Dict[str, List[float]] = {}
    away_ga: Dict[str, List[float]] = {}
    all_home_goals: List[float] = []
    all_away_goals: List[float] = []

    sorted_matches = sorted(finished_matches, key=lambda m: (m.get("matchday") or 0, m.get("utcDate", "")))
    for m in sorted_matches:
        h_raw = m.get("homeTeam", {}).get("name")
        a_raw = m.get("awayTeam", {}).get("name")
        h_key, a_key = normalize_team(h_raw), normalize_team(a_raw)
        ft = (m.get("score") or {}).get("fullTime") or {}
        hg, ag = ft.get("home"), ft.get("away")
        if not h_key or not a_key or hg is None or ag is None:
            continue

        hg_f, ag_f = float(hg), float(ag)
        elo.setdefault(h_key, 1500.0)
        elo.setdefault(a_key, 1500.0)

        h_elo = elo[h_key]
        a_elo = elo[a_key]
        exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + HOME_ELO_ADVANTAGE)) / 400.0))
        exp_a = 1.0 - exp_h

        if hg_f > ag_f:
            act_h, act_a = 1.0, 0.0
        elif hg_f < ag_f:
            act_h, act_a = 0.0, 1.0
        else:
            act_h, act_a = 0.5, 0.5

        goal_diff_mult = math.log(abs(hg_f - ag_f) + 1.0) + 1.0
        k_factor = 18.0 * goal_diff_mult
        elo[h_key] = h_elo + k_factor * (act_h - exp_h)
        elo[a_key] = a_elo + k_factor * (act_a - exp_a)

        dt = parse_datetime(m.get("utcDate"))
        if dt:
            last_played[h_key] = dt
            last_played[a_key] = dt

        home_gf.setdefault(h_key, []).append(hg_f)
        home_ga.setdefault(h_key, []).append(ag_f)
        away_gf.setdefault(a_key, []).append(ag_f)
        away_ga.setdefault(a_key, []).append(hg_f)
        all_home_goals.append(hg_f)
        all_away_goals.append(ag_f)

    league_home_avg = float(np.mean(all_home_goals)) if all_home_goals else 1.48
    league_away_avg = float(np.mean(all_away_goals)) if all_away_goals else 1.18

    return {
        "elo": elo,
        "last_played": last_played,
        "home_gf": home_gf,
        "home_ga": home_ga,
        "away_gf": away_gf,
        "away_ga": away_ga,
        "league_home_avg": max(0.85, league_home_avg),
        "league_away_avg": max(0.70, league_away_avg),
        "attack_power": attack_power,
    }


def _team_venue_rate(values: List[float], fallback: float, window: int = 12) -> float:
    if not values:
        return fallback
    recent = values[-window:]
    weights = np.linspace(0.65, 1.0, len(recent))
    weighted_avg = float(np.average(recent, weights=weights))
    prior_weight = 4.0
    return (weighted_avg * len(recent) + fallback * prior_weight) / (len(recent) + prior_weight)


def calibrate_probabilities(
    home_win: float,
    draw: float,
    away_win: float,
    over25: float,
    under25: float,
    shrink: float = DEFAULT_CALIBRATION_SHRINK,
) -> Tuple[float, float, float, float, float]:
    s = clamp(shrink, 0.0, 0.55)
    cal_h = (1.0 - s) * home_win + s * 0.37
    cal_d = (1.0 - s) * draw + s * 0.27
    cal_a = (1.0 - s) * away_win + s * 0.36
    tot_1x2 = cal_h + cal_d + cal_a
    cal_h, cal_d, cal_a = cal_h / tot_1x2, cal_d / tot_1x2, cal_a / tot_1x2

    cal_o = (1.0 - s) * over25 + s * 0.50
    cal_u = (1.0 - s) * under25 + s * 0.50
    tot_ou = cal_o + cal_u
    cal_o, cal_u = cal_o / tot_ou, cal_u / tot_ou

    return cal_h, cal_d, cal_a, cal_o, cal_u


def _compute_gd_and_xg_rates(
    matrix: np.ndarray,
    lam_home: float,
    lam_away: float,
    home_win: float,
    draw: float,
    away_win: float,
    over25: float,
    under25: float,
) -> Tuple[float, float, float, float]:
    """Compute Goal Difference & Expected Goals prediction probabilities from score matrix."""
    expected_gd = lam_home - lam_away
    expected_total_goals = lam_home + lam_away

    target_gd_int = int(round(clamp(expected_gd, -4.0, 4.0)))
    gd_margin_prob = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            diff = i - j
            if abs(diff - target_gd_int) <= 1:
                gd_margin_prob += float(matrix[i, j])

    dominant_1x2 = max(home_win, draw, away_win)
    gd_pred_rate = clamp(0.55 * gd_margin_prob + 0.45 * dominant_1x2, 0.35, 0.90)

    target_tot_int = int(round(clamp(expected_total_goals, 0.0, 7.0)))
    xg_range_prob = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            tot = i + j
            if abs(tot - target_tot_int) <= 1:
                xg_range_prob += float(matrix[i, j])

    dominant_ou = max(over25, under25)
    xg_pred_rate = clamp(0.55 * xg_range_prob + 0.45 * dominant_ou, 0.35, 0.90)

    return expected_gd, expected_total_goals, gd_pred_rate, xg_pred_rate


def predict_match(
    home_name: str,
    away_name: str,
    kickoff_dt: Optional[datetime],
    ratings_data: Dict[str, Any],
    *,
    home_tactical_adj: float = 0.0,
    away_tactical_adj: float = 0.0,
    odds_blend_weight: float = 0.0,
    odds_parsed: Optional[Dict[str, Any]] = None,
    injury_penalty_home: float = 0.0,
    injury_penalty_away: float = 0.0,
    calibration_shrink: float = DEFAULT_CALIBRATION_SHRINK,
) -> Dict[str, Any]:
    h_key, a_key = normalize_team(home_name), normalize_team(away_name)
    elo_map = ratings_data["elo"]
    last_played = ratings_data["last_played"]
    h_elo = elo_map.get(h_key, 1500.0)
    a_elo = elo_map.get(a_key, 1500.0)

    league_h_avg = ratings_data["league_home_avg"]
    league_a_avg = ratings_data["league_away_avg"]
    atk_pow = ratings_data.get("attack_power", DEFAULT_ATTACK_POWER)

    h_att_rate = _team_venue_rate(ratings_data["home_gf"].get(h_key, []), league_h_avg)
    h_def_rate = _team_venue_rate(ratings_data["home_ga"].get(h_key, []), league_a_avg)
    a_att_rate = _team_venue_rate(ratings_data["away_gf"].get(a_key, []), league_a_avg)
    a_def_rate = _team_venue_rate(ratings_data["away_ga"].get(a_key, []), league_h_avg)

    h_att_idx = clamp((h_att_rate / league_h_avg) ** atk_pow, 0.65, 1.48)
    a_def_idx = clamp((a_def_rate / league_h_avg) ** atk_pow, 0.65, 1.48)
    a_att_idx = clamp((a_att_rate / league_a_avg) ** atk_pow, 0.65, 1.48)
    h_def_idx = clamp((h_def_rate / league_a_avg) ** atk_pow, 0.65, 1.48)

    elo_diff = clamp((h_elo + HOME_ELO_ADVANTAGE) - a_elo, -320.0, 320.0)
    strength_ratio = 10.0 ** (elo_diff / 400.0)
    elo_h_factor = clamp(strength_ratio ** 0.22, 0.78, 1.32)
    elo_a_factor = clamp(strength_ratio ** (-0.22), 0.76, 1.28)

    rest_days_h: Optional[float] = None
    rest_days_a: Optional[float] = None
    rest_mult_h = 1.0
    rest_mult_a = 1.0
    if kickoff_dt:
        if h_key in last_played:
            rest_days_h = (kickoff_dt - last_played[h_key]).total_seconds() / 86400.0
            if rest_days_h < 3.5:
                rest_mult_h = 0.94
        if a_key in last_played:
            rest_days_a = (kickoff_dt - last_played[a_key]).total_seconds() / 86400.0
            if rest_days_a < 3.5:
                rest_mult_a = 0.94

    tac_mult_h = math.exp(home_tactical_adj * 0.07)
    tac_mult_a = math.exp(away_tactical_adj * 0.07)
    inj_mult_h = clamp(1.0 - injury_penalty_home, 0.70, 1.0)
    inj_mult_a = clamp(1.0 - injury_penalty_away, 0.70, 1.0)

    lam_home = clamp(
        league_h_avg * h_att_idx * a_def_idx * elo_h_factor * rest_mult_h * tac_mult_h * inj_mult_h,
        0.45,
        3.60,
    )
    lam_away = clamp(
        league_a_avg * a_att_idx * h_def_idx * elo_a_factor * rest_mult_a * tac_mult_a * inj_mult_a,
        0.40,
        3.30,
    )

    matrix = np.zeros((MAX_GOALS, MAX_GOALS), dtype=float)
    pmf_h = [math.exp(-lam_home) * (lam_home ** i) / math.factorial(i) for i in range(MAX_GOALS)]
    pmf_a = [math.exp(-lam_away) * (lam_away ** j) / math.factorial(j) for j in range(MAX_GOALS)]

    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            tau = _dixon_coles_tau(i, j, lam_home, lam_away, DIXON_COLES_RHO)
            matrix[i, j] = pmf_h[i] * pmf_a[j] * tau

    total_mass = float(np.sum(matrix))
    if total_mass > 0:
        matrix /= total_mass

    raw_home = float(np.sum(np.tril(matrix, -1)))
    raw_draw = float(np.sum(np.diag(matrix)))
    raw_away = float(np.sum(np.triu(matrix, 1)))

    raw_over25 = 0.0
    raw_under25 = 0.0
    home_2plus_goals = 0.0
    away_2plus_goals = 0.0
    tight_score_prob = 0.0
    score_list: List[Tuple[str, float]] = []

    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            score_str = f"{i}-{j}"
            score_list.append((score_str, prob))
            if score_str in {"1-1", "1-0", "0-1"}:
                tight_score_prob += prob
            if i + j >= 3:
                raw_over25 += prob
            else:
                raw_under25 += prob
            if i >= 2:
                home_2plus_goals += prob
            if j >= 2:
                away_2plus_goals += prob

    score_list.sort(key=lambda x: x[1], reverse=True)

    home_win, draw, away_win, over25, under25 = calibrate_probabilities(
        raw_home,
        raw_draw,
        raw_away,
        raw_over25,
        raw_under25,
        shrink=calibration_shrink,
    )

    mkt_h2h = (odds_parsed or {}).get("h2h_market_probability") or {}
    if odds_blend_weight > 0 and all(k in mkt_h2h for k in ("home", "draw", "away")):
        w = clamp(odds_blend_weight, 0.0, 0.85)
        home_win = (1.0 - w) * home_win + w * float(mkt_h2h["home"])
        draw = (1.0 - w) * draw + w * float(mkt_h2h["draw"])
        away_win = (1.0 - w) * away_win + w * float(mkt_h2h["away"])
        s = home_win + draw + away_win
        home_win, draw, away_win = home_win / s, draw / s, away_win / s

    mkt_tot = (odds_parsed or {}).get("totals25_market_probability") or {}
    if odds_blend_weight > 0 and "over" in mkt_tot and "under" in mkt_tot:
        w = clamp(odds_blend_weight, 0.0, 0.85)
        over25 = (1.0 - w) * over25 + w * float(mkt_tot["over"])
        under25 = (1.0 - w) * under25 + w * float(mkt_tot["under"])
        ts = over25 + under25
        over25, under25 = over25 / ts, under25 / ts

    expected_gd, expected_total_goals, gd_pred_rate, xg_pred_rate = _compute_gd_and_xg_rates(
        matrix=matrix,
        lam_home=lam_home,
        lam_away=lam_away,
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        over25=over25,
        under25=under25,
    )

    implied_myanmar = derive_model_myanmar_lines(
        matrix=matrix,
        home_name=home_name,
        away_name=away_name,
        expected_gd=expected_gd,
        expected_total_goals=expected_total_goals,
    )

    is_s1 = (home_win >= draw) and (home_win >= away_win) and (home_win >= 0.62)
    is_so = over25 >= 0.62

    return {
        "home_elo": h_elo,
        "away_elo": a_elo,
        "lam_home": lam_home,
        "lam_away": lam_away,
        "expected_gd": expected_gd,
        "expected_total_goals": expected_total_goals,
        "gd_pred_rate": gd_pred_rate,
        "xg_pred_rate": xg_pred_rate,
        "tight_score_prob": tight_score_prob,
        "rest_days_h": rest_days_h,
        "rest_days_a": rest_days_a,
        "score_matrix": matrix,
        "implied_myanmar": implied_myanmar,
        "top_scores": score_list[:5],
        "is_s1": is_s1,
        "is_so": is_so,
        "is_s1_and_so": is_s1 and is_so,
        "probabilities": {
            "home_win": home_win,
            "draw": draw,
            "away_win": away_win,
            "over25": over25,
            "under25": under25,
            "home_2plus_goals": home_2plus_goals,
            "away_2plus_goals": away_2plus_goals,
        },
    }


def _rate_tier_label(prob: float, min_strong_prob: float = 0.62) -> str:
    if prob >= min_strong_prob:
        return "Strong"
    if prob >= 0.55:
        return "Moderate"
    return "Weak"


def _pick_status_tag(prob: float, min_strong_prob: float) -> str:
    if prob >= min_strong_prob:
        return "Strong"
    if prob >= 0.55:
        return "Moderate"
    return "Skip"


def _safe_rate(hits: int, total: int) -> Optional[float]:
    return (hits / total) if total > 0 else None


def _fmt_rate(val: Optional[float], count: int) -> str:
    if val is None or count == 0:
        return "— (0)"
    return f"{val * 100:.1f}% ({count})"


def run_auto_backtest(
    finished_matches: List[Dict[str, Any]],
    attack_power: float = DEFAULT_ATTACK_POWER,
    warmup_matches: int = 10,
    min_strong_prob: float = 0.62,
    calibration_shrink: float = DEFAULT_CALIBRATION_SHRINK,
) -> Dict[str, Any]:
    """Run expanding-window backtest using Whole-Number Model Implied Myanmar Lines + Ref."""
    sorted_matches = sorted(finished_matches, key=lambda m: (m.get("matchday") or 0, m.get("utcDate", "")))
    valid = []
    for m in sorted_matches:
        h_n = m.get("homeTeam", {}).get("name")
        a_n = m.get("awayTeam", {}).get("name")
        ft = (m.get("score") or {}).get("fullTime") or {}
        if h_n and a_n and ft.get("home") is not None and ft.get("away") is not None:
            valid.append(m)

    if len(valid) <= warmup_matches:
        return {
            "evaluated": 0,
            "total_season_matches": len(valid),
            "analytics": {},
            "rows": [],
        }

    split_idx = max(5, warmup_matches)
    history = valid[:split_idx]
    test_set = valid[split_idx:]

    res_hits = 0
    strong_1x2_n = 0
    strong_1x2_hits = 0
    strong_1_n = 0
    strong_1_hits = 0
    strong_2_n = 0
    strong_2_hits = 0

    mod_1x2_n = 0
    mod_1x2_hits = 0
    mod_1_n = 0
    mod_1_hits = 0
    mod_2_n = 0
    mod_2_hits = 0

    strong_gd_n = 0
    strong_gd_hits = 0
    mod_gd_n = 0
    mod_gd_hits = 0

    ou_hits = 0
    strong_ou_n = 0
    strong_ou_hits = 0
    strong_o_n = 0
    strong_o_hits = 0
    strong_u_n = 0
    strong_u_hits = 0

    mod_ou_n = 0
    mod_ou_hits = 0
    mod_o_n = 0
    mod_o_hits = 0
    mod_u_n = 0
    mod_u_hits = 0

    strong_xg_n = 0
    strong_xg_hits = 0
    mod_xg_n = 0
    mod_xg_hits = 0

    exact_hits = 0
    brier_scores: List[float] = []
    log_losses: List[float] = []
    top_pred_probs: List[float] = []
    top_pred_hits: List[float] = []

    rows: List[Dict[str, Any]] = []

    for m in test_set:
        ratings_snapshot = build_ratings_and_xg_stats(history, attack_power=attack_power)
        h_n = m["homeTeam"]["name"]
        a_n = m["awayTeam"]["name"]
        md_num = m.get("matchday") or "—"
        dt = parse_datetime(m.get("utcDate"))
        pred = predict_match(
            h_n,
            a_n,
            dt,
            ratings_snapshot,
            calibration_shrink=calibration_shrink,
        )
        p = pred["probabilities"]
        est_mm = pred["implied_myanmar"]

        hg = int(m["score"]["fullTime"]["home"])
        ag = int(m["score"]["fullTime"]["away"])
        actual_score = f"{hg}-{ag}"
        actual_tot_goals = hg + ag

        actual_res = "Home" if hg > ag else ("Away" if ag > hg else "Draw")
        y_vec = [
            1.0 if actual_res == "Home" else 0.0,
            1.0 if actual_res == "Draw" else 0.0,
            1.0 if actual_res == "Away" else 0.0,
        ]
        p_vec = [
            clamp(float(p["home_win"]), 1e-6, 1.0 - 1e-6),
            clamp(float(p["draw"]), 1e-6, 1.0 - 1e-6),
            clamp(float(p["away_win"]), 1e-6, 1.0 - 1e-6),
        ]
        brier_scores.append(sum((pv - yv) ** 2 for pv, yv in zip(p_vec, y_vec)) / 3.0)
        actual_idx = 0 if actual_res == "Home" else (1 if actual_res == "Draw" else 2)
        log_losses.append(-math.log(p_vec[actual_idx]))

        pred_res, pred_res_prob = max(
            [("Home", p["home_win"]), ("Draw", p["draw"]), ("Away", p["away_win"])],
            key=lambda x: x[1],
        )
        res_ok = pred_res == actual_res
        if res_ok:
            res_hits += 1

        if pred_res_prob >= min_strong_prob:
            strong_1x2_n += 1
            if res_ok:
                strong_1x2_hits += 1
            if pred_res == "Home":
                strong_1_n += 1
                if res_ok:
                    strong_1_hits += 1
            elif pred_res == "Away":
                strong_2_n += 1
                if res_ok:
                    strong_2_hits += 1
        elif pred_res_prob >= 0.55:
            mod_1x2_n += 1
            if res_ok:
                mod_1x2_hits += 1
            if pred_res == "Home":
                mod_1_n += 1
                if res_ok:
                    mod_1_hits += 1
            elif pred_res == "Away":
                mod_2_n += 1
                if res_ok:
                    mod_2_hits += 1

        gd_rate = float(pred.get("gd_pred_rate", 0.5))
        fav_actual_gd = float(hg - ag) if est_mm["fav_side"] == "home" else float(ag - hg)
        body_payout = evaluate_asian_handicap_payout(
            goal_diff_for_fav=fav_actual_gd,
            fav_handicap_whole=int(est_mm["body_line"]),
            juice=int(est_mm["body_juice"]),
        )
        if gd_rate >= min_strong_prob:
            if body_payout >= 0.1:
                strong_gd_n += 1
                strong_gd_hits += 1
            elif body_payout <= -0.1:
                strong_gd_n += 1
        elif gd_rate >= 0.55:
            if body_payout >= 0.1:
                mod_gd_n += 1
                mod_gd_hits += 1
            elif body_payout <= -0.1:
                mod_gd_n += 1

        actual_ou = "Over 2.5" if actual_tot_goals >= 3 else "Under 2.5"
        if p["over25"] >= p["under25"]:
            pred_ou, pred_ou_prob = "Over 2.5", p["over25"]
        else:
            pred_ou, pred_ou_prob = "Under 2.5", p["under25"]

        ou_ok = pred_ou == actual_ou
        if ou_ok:
            ou_hits += 1

        if pred_ou_prob >= min_strong_prob:
            strong_ou_n += 1
            if ou_ok:
                strong_ou_hits += 1
            if pred_ou == "Over 2.5":
                strong_o_n += 1
                if ou_ok:
                    strong_o_hits += 1
            else:
                strong_u_n += 1
                if ou_ok:
                    strong_u_hits += 1
        elif pred_ou_prob >= 0.55:
            mod_ou_n += 1
            if ou_ok:
                mod_ou_hits += 1
            if pred_ou == "Over 2.5":
                mod_o_n += 1
                if ou_ok:
                    mod_o_hits += 1
            else:
                mod_u_n += 1
                if ou_ok:
                    mod_u_hits += 1

        xg_rate = float(pred.get("xg_pred_rate", 0.5))
        g_line = int(est_mm["goal_line"])
        g_juice = int(est_mm["goal_juice"])
        goal_payout = evaluate_totals_payout(
            total_goals=float(actual_tot_goals),
            goal_line_whole=g_line,
            juice=g_juice,
            side="over",
        )
        xg_hit_flag: Optional[bool] = None
        if goal_payout >= 0.1 or float(actual_tot_goals) > float(g_line):
            xg_hit_flag = True
        elif goal_payout <= -0.1 or float(actual_tot_goals) < float(g_line):
            xg_hit_flag = False

        if xg_hit_flag is not None:
            if xg_rate >= min_strong_prob:
                strong_xg_n += 1
                if xg_hit_flag:
                    strong_xg_hits += 1
            elif xg_rate >= 0.55:
                mod_xg_n += 1
                if xg_hit_flag:
                    mod_xg_hits += 1

        top_exact = pred["top_scores"][0][0] if pred.get("top_scores") else ""
        exact_ok = top_exact == actual_score
        if exact_ok:
            exact_hits += 1

        top_prob, top_hit = (
            (pred_res_prob, 1.0 if res_ok else 0.0)
            if pred_res_prob >= pred_ou_prob
            else (pred_ou_prob, 1.0 if ou_ok else 0.0)
        )
        top_pred_probs.append(top_prob)
        top_pred_hits.append(top_hit)

        best_prob = max(pred_res_prob, pred_ou_prob)
        status_tag = _pick_status_tag(best_prob, min_strong_prob)
        res_cell = f"Skip ({pred_res} {pred_res_prob*100:.0f}%)" if pred_res_prob < 0.55 else f"{pred_res} ({pred_res_prob*100:.0f}%)"
        ou_cell = f"Skip ({pred_ou} {pred_ou_prob*100:.0f}%)" if pred_ou_prob < 0.55 else f"{pred_ou} ({pred_ou_prob*100:.0f}%)"

        rows.append({
            "MD": f"MD {md_num}",
            "Match": f"{h_n} vs {a_n}",
            "Score": actual_score,
            "Est. MM Odds": f"{est_mm['body_token']} (Ref:{format_ref_line(est_mm['raw_body_line'])}) / {est_mm['goal_token']} (Ref:{format_ref_line(est_mm['raw_goal_line'])})",
            "Status": status_tag,
            "1X2 Pick": res_cell,
            "1X2": "⏭️" if pred_res_prob < 0.55 else ("✅" if res_ok else "❌"),
            "O/U Pick": ou_cell,
            "O/U": "⏭️" if pred_ou_prob < 0.55 else ("✅" if ou_ok else "❌"),
            "Top Score": f"{top_exact} {'✅' if exact_ok else '❌'}",
        })

        history.append(m)

    n_eval = len(rows)
    mean_pred_prob = float(np.mean(top_pred_probs)) if top_pred_probs else None
    mean_actual_hit = float(np.mean(top_pred_hits)) if top_pred_hits else None
    cal_gap = abs(mean_pred_prob - mean_actual_hit) if (mean_pred_prob is not None and mean_actual_hit is not None) else None
    cal_score = max(0.0, 1.0 - cal_gap) if cal_gap is not None else None

    analytics = {
        "1x2": {
            "Overall 1×2 Hit Rate": _fmt_rate(_safe_rate(res_hits, n_eval), n_eval),
            "Strong 1×2": _fmt_rate(_safe_rate(strong_1x2_hits, strong_1x2_n), strong_1x2_n),
            "Strong 1": _fmt_rate(_safe_rate(strong_1_hits, strong_1_n), strong_1_n),
            "Strong 2": _fmt_rate(_safe_rate(strong_2_hits, strong_2_n), strong_2_n),
            "Moderate 1×2": _fmt_rate(_safe_rate(mod_1x2_hits, mod_1x2_n), mod_1x2_n),
            "Moderate 1": _fmt_rate(_safe_rate(mod_1_hits, mod_1_n), mod_1_n),
            "Moderate 2": _fmt_rate(_safe_rate(mod_2_hits, mod_2_n), mod_2_n),
            "Strong Goal Difference": _fmt_rate(_safe_rate(strong_gd_hits, strong_gd_n), strong_gd_n),
            "Moderate Goal Difference": _fmt_rate(_safe_rate(mod_gd_hits, mod_gd_n), mod_gd_n),
        },
        "ou": {
            "Overall O/U Hit Rate": _fmt_rate(_safe_rate(ou_hits, n_eval), n_eval),
            "Strong O/U": _fmt_rate(_safe_rate(strong_ou_hits, strong_ou_n), strong_ou_n),
            "Strong O": _fmt_rate(_safe_rate(strong_o_hits, strong_o_n), strong_o_n),
            "Strong U": _fmt_rate(_safe_rate(strong_u_hits, strong_u_n), strong_u_n),
            "Moderate O/U": _fmt_rate(_safe_rate(mod_ou_hits, mod_ou_n), mod_ou_n),
            "Moderate O": _fmt_rate(_safe_rate(mod_o_hits, mod_o_n), mod_o_n),
            "Moderate U": _fmt_rate(_safe_rate(mod_u_hits, mod_u_n), mod_u_n),
            "Strong Expected Goals": _fmt_rate(_safe_rate(strong_xg_hits, strong_xg_n), strong_xg_n),
            "Moderate Expected Goals": _fmt_rate(_safe_rate(mod_xg_hits, mod_xg_n), mod_xg_n),
        },
        "quality": {
            "Exact Score Accuracy": _fmt_rate(_safe_rate(exact_hits, n_eval), n_eval),
            "Brier Score": f"{float(np.mean(brier_scores)):.4f}" if brier_scores else "—",
            "Log Loss": f"{float(np.mean(log_losses)):.4f}" if log_losses else "—",
            "Probability Calibration": (
                f"{cal_score*100:.1f}% (Pred {mean_pred_prob*100:.1f}% vs Act {mean_actual_hit*100:.1f}%)"
                if cal_score is not None and mean_pred_prob is not None and mean_actual_hit is not None
                else "—"
            ),
        },
    }

    return {
        "evaluated": n_eval,
        "total_season_matches": len(valid),
        "analytics": analytics,
        "rows": list(reversed(rows)),
    }


# -----------------------------
# Burmese Detailed Analysis Engine
# -----------------------------


def _confidence_tier(prob: float, min_strong_prob: float) -> str:
    if prob >= min_strong_prob:
        return "Strong PICK (ခိုင်မာသော ရွေးချယ်မှု)"
    if prob >= 0.55:
        return "Moderate / CAUTION (သတိထား ရွေးချယ်ရန်)"
    return "Skip / NO BET (ဖြစ်နိုင်ခြေနည်း — ကျော်သင့်သည်)"


def _pick_score(prob: float, vb: Optional[Dict[str, Any]], odds_fetched: bool, min_strong_prob: float) -> float:
    if prob < 0.55:
        return prob * 40.0 - 25.0
    score = prob * 100.0
    if prob >= min_strong_prob:
        score += 12.0
    if odds_fetched and vb:
        ev = vb.get("Expected value") or 0.0
        edge = vb.get("Edge") or 0.0
        if ev > 0:
            score += min(ev, 0.25) * 18.0 + min(max(0.0, edge), 0.15) * 20.0
        elif ev < -0.12:
            score += max(ev, -0.35) * 20.0
    return score


def _fit_verdict_text(profit_prob: float, exp_payout: float) -> str:
    if profit_prob >= 0.55 and exp_payout > 2.0:
        return f"ကြေးကိုက်နိုင်ခြေ မြင့်မားသည် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
    if profit_prob >= 0.48 and exp_payout >= -3.0:
        return f"ကြေးမျှတ / သတိထားရွေးချယ်ရန် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
    return f"ကြေးမကိုက်နိုင်ပါ / ကြေးပြင်းသည် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"


def build_detailed_burmese_analysis(
    home_name: str,
    away_name: str,
    model: Dict[str, Any],
    odds_parsed: Dict[str, Any],
    value_bets: List[Dict[str, Any]],
    myanmar_bundle: Dict[str, Any],
    team_news_summary: Dict[str, Any],
    odds_fetched: bool,
    live_fetched: bool,
    min_strong_prob: float = 0.62,
) -> str:
    p = model["probabilities"]
    gd = model["expected_gd"]
    lam_h = model["lam_home"]
    lam_a = model["lam_away"]
    total_xg = lam_h + lam_a
    gd_rate = float(model.get("gd_pred_rate", 0.5))
    xg_rate = float(model.get("xg_pred_rate", 0.5))
    tight_p = model.get("tight_score_prob", 0.0) * 100.0

    vb_by_key = {row["key"]: row for row in value_bets}

    home_score = _pick_score(p["home_win"], vb_by_key.get("home"), odds_fetched, min_strong_prob)
    away_score = _pick_score(p["away_win"], vb_by_key.get("away"), odds_fetched, min_strong_prob)
    if home_score >= away_score:
        best_team_label = f"အိမ်ကွင်းအသင်း ({home_name})"
        best_team_prob = p["home_win"]
        best_team_vb = vb_by_key.get("home")
    else:
        best_team_label = f"အဝေးကွင်းအသင်း ({away_name})"
        best_team_prob = p["away_win"]
        best_team_vb = vb_by_key.get("away")

    over_score = _pick_score(p["over25"], vb_by_key.get("over25"), odds_fetched, min_strong_prob)
    under_score = _pick_score(p["under25"], vb_by_key.get("under25"), odds_fetched, min_strong_prob)
    if over_score >= under_score:
        best_ou_label = "ဂိုးပေါင်းအပေါ် (Over 2.5 goals)"
        best_ou_prob = p["over25"]
        best_ou_vb = vb_by_key.get("over25")
    else:
        best_ou_label = "ဂိုးပေါင်းအောက် (Under 2.5 goals)"
        best_ou_prob = p["under25"]
        best_ou_vb = vb_by_key.get("under25")

    overall_options = [
        (best_team_label, best_team_prob, best_team_vb, home_score if home_score >= away_score else away_score),
        (best_ou_label, best_ou_prob, best_ou_vb, max(over_score, under_score)),
    ]
    best_overall_label, best_overall_prob, best_overall_vb, _ = max(overall_options, key=lambda x: x[3])

    lines: List[str] = ["### အသေးစိတ် သုံးသပ်ချက်", ""]

    if best_overall_prob < 0.55:
        lines.append("၁။ **အရွေးချယ်သင့်ဆုံး — Skip / NO BET (ရှင်းလင်းသော အသာစီးမရှိသေးပါ):**")
        lines.append(
            f"* ဤပွဲတွင် မည်သည့်ရွေးချယ်မှုမှ ဖြစ်နိုင်ခြေ **55% အထက်** မရောက်ရှိသေးဘဲ "
            f"ခန့်မှန်းဂိုးစုစုပေါင်းမှာ **{total_xg:.2f} ဂိုး** (အိမ်ကွင်း **{lam_h:.2f}** / အဝေးကွင်း **{lam_a:.2f}**) ဖြစ်ပါသည်။"
        )
        lines.append("* အမှားနှုန်း လျှော့ချရန် အတင်းမရွေးဘဲ **Skip** လုပ်သင့်သော ပွဲအဖြစ် သတ်မှတ်ပါသည်။")
    else:
        tier_txt = _confidence_tier(best_overall_prob, min_strong_prob)
        lines.append(f"၁။ **အရွေးချယ်သင့်ဆုံး - {best_overall_label} [{tier_txt}]:**")
        d1 = (
            f"ရွေးချယ်မှု၏ Calibrated Model ဖြစ်နိုင်ခြေမှာ **{best_overall_prob * 100:.1f}%** ရှိပြီး "
            f"ခန့်မှန်းဂိုးစုစုပေါင်းမှာ **{total_xg:.2f} ဂိုး** (အိမ်ကွင်း **{lam_h:.2f}** / အဝေးကွင်း **{lam_a:.2f}**) ဖြစ်ပါသည်။"
        )
        if odds_fetched and best_overall_vb:
            ov_odds = best_overall_vb["Best odds"]
            ov_ev = (best_overall_vb["Expected value"] or 0.0) * 100.0
            ov_edge = (best_overall_vb["Edge"] or 0.0) * 100.0
            mkt_p = best_overall_vb.get("No-vig market probability")
            mkt_txt = f" (No-vig ဈေးကွက် {mkt_p * 100:.1f}%)" if mkt_p is not None else ""
            lines.append(f"* {d1} အကောင်းဆုံး ပေါက်ကြေးမှာ **{ov_odds:.2f}** ရှိပြီး **Edge {ov_edge:+.1f} pp**{mkt_txt}၊ **EV {ov_ev:+.1f}%** ဖြစ်ပါသည်။")
        else:
            lines.append(f"* {d1}")
            if not odds_fetched:
                lines.append("* Odds API မခေါ်ရသေးသဖြင့် Value Bet (Odds / Edge / EV) တွက်ချက်မှု မပါဝင်သေးပါ။")

        if tight_p >= 24.0 or p["draw"] >= 0.26:
            lines.append(
                f"* **သတိပေးချက် (Tight / Draw Risk):** သရေဖြစ်နိုင်ခြေ **{p['draw']*100:.1f}%** နှင့် `1-1` / `1-0` / `0-1` ရလဒ်စုစုပေါင်း **{tight_p:.1f}%** ရှိနေသဖြင့် ပွဲကျပ်နိုင်ခြေ ရှိပါသည်။"
            )

    lines.append("")

    home_2p = p["home_2plus_goals"] * 100.0
    away_2p = p["away_2plus_goals"] * 100.0
    gd_tier = _rate_tier_label(gd_rate, min_strong_prob)
    body_fit = myanmar_bundle["body_fit"]
    body_verdict = _fit_verdict_text(body_fit["profit_prob"], body_fit["expected_payout"])

    lines.append(f"၂။ **1×2 ခန့်မှန်းချက် - အိမ်ကွင်း ({home_name}) vs အဝေးကွင်း ({away_name}):**")
    lines.append(
        f"* အိမ်ကွင်း ({home_name}) နိုင်ခြေ **{p['home_win']*100:.1f}%**၊ သရေ **{p['draw']*100:.1f}%**၊ အဝေးကွင်း ({away_name}) နိုင်ခြေ **{p['away_win']*100:.1f}%** ရှိပြီး "
        f"ခန့်မှန်းဂိုးကွာခြားချက် (**Expected Goal Difference**) က **{gd:+.2f} ဂိုး** ဖြစ်ပါသည်။"
    )
    lines.append(
        f"* {home_name} က ၂ ဂိုးပြတ်နိုင်ခြေ **{home_2p:.1f}%** ရှိပြီး {away_name} က ၂ ဂိုးပြတ်နိုင်ခြေ **{away_2p:.1f}%** ရှိပါသည်။"
    )

    h_vb = vb_by_key.get("home")
    a_vb = vb_by_key.get("away")
    if odds_fetched and (h_vb or a_vb):
        vb_parts: List[str] = []
        if h_vb:
            vb_parts.append(f"အိမ်ကွင်း Odds {h_vb['Best odds']:.2f} / EV {(h_vb['Expected value'] or 0)*100:+.1f}%")
        if a_vb:
            vb_parts.append(f"အဝေးကွင်း Odds {a_vb['Best odds']:.2f} / EV {(a_vb['Expected value'] or 0)*100:+.1f}%")
        lines.append(f"* **Value Bet Finder (1X2):** {' | '.join(vb_parts)} ဖြစ်ပါသည်။")

    team_tier = _confidence_tier(best_team_prob, min_strong_prob)
    team_extra = ""
    if odds_fetched and best_team_vb:
        team_extra = f" (Odds {best_team_vb['Best odds']:.2f}, EV {(best_team_vb['Expected value'] or 0)*100:+.1f}%)"
    lines.append(
        f"* **1×2 အောက်ခြေမှတ်ချက် — ရွေးချယ်လို့ အကောင်းဆုံးမှာ {best_team_label} "
        f"(Model {best_team_prob*100:.1f}%{team_extra}) — {team_tier} ဖြစ်ပါသည်။**"
    )
    lines.append(
        f"* **Goal Difference Prediction Rate (Goal Difference မှန်ကန်နိုင်ခြေ):** **{gd_rate*100:.1f}%** — **{gd_tier}** | "
        f"မြန်မာဘော်ဒီကြေး **{myanmar_bundle['body_display']}** [{myanmar_bundle['body_source']}] အရ — **{body_verdict}**။"
    )

    lines.append("")

    xg_tier = _rate_tier_label(xg_rate, min_strong_prob)
    goal_fit = myanmar_bundle["goal_fit"]
    goal_verdict = _fit_verdict_text(goal_fit["profit_prob"], goal_fit["expected_payout"])
    ou_side_mm = "ဂိုးပေါင်းအပေါ် (Over)" if myanmar_bundle["ou_side"] == "over" else "ဂိုးပေါင်းအောက် (Under)"

    lines.append("၃။ **O/U ခန့်မှန်းချက် - ဂိုးပေါင်းအပေါ် (Over 2.5) vs ဂိုးပေါင်းအောက် (Under 2.5):**")
    over_txt = f"ဂိုးပေါင်းအပေါ် (Over 2.5) ဖြစ်နိုင်ခြေ **{p['over25']*100:.1f}%**"
    under_txt = f"ဂိုးပေါင်းအောက် (Under 2.5) ဖြစ်နိုင်ခြေ **{p['under25']*100:.1f}%**"
    if odds_fetched:
        o_vb = vb_by_key.get("over25")
        u_vb = vb_by_key.get("under25")
        if o_vb:
            over_txt += f" (Best Odds {o_vb['Best odds']:.2f}, EV {(o_vb['Expected value'] or 0)*100:+.1f}%)"
        if u_vb:
            under_txt += f" (Best Odds {u_vb['Best odds']:.2f}, EV {(u_vb['Expected value'] or 0)*100:+.1f}%)"
    lines.append(f"* {over_txt} နှင့် {under_txt} ရှိပြီး မျှော်မှန်းဂိုးစုစုပေါင်းမှာ **{total_xg:.2f} ဂိုး** ဖြစ်ပါသည်။")

    ou_tier = _confidence_tier(best_ou_prob, min_strong_prob)
    ou_extra = ""
    if odds_fetched and best_ou_vb:
        ou_extra = f" (Odds {best_ou_vb['Best odds']:.2f}, EV {(best_ou_vb['Expected value'] or 0)*100:+.1f}%)"
    lines.append(
        f"* **O/U အောက်ခြေမှတ်ချက် — ရွေးချယ်လို့ အကောင်းဆုံးမှာ {best_ou_label} "
        f"(Model {best_ou_prob*100:.1f}%{ou_extra}) — {ou_tier} ဖြစ်ပါသည်။**"
    )
    lines.append(
        f"* **Expected Goals Prediction Rate (Expected Goals မှန်ကန်နိုင်ခြေ):** **{xg_rate*100:.1f}%** — **{xg_tier}** | "
        f"မြန်မာဂိုးပေါင်းကြေး **{myanmar_bundle['goal_display']}** ({ou_side_mm}) [{myanmar_bundle['goal_source']}] အရ — **{goal_verdict}**။"
    )

    lines.append("")

    lines.append("၄။ **Lineup နှင့် Injury List သုံးသပ်ချက် (Live Football API):**")
    if live_fetched and team_news_summary.get("has_data"):
        h_inj = team_news_summary.get("home_injuries") or []
        a_inj = team_news_summary.get("away_injuries") or []
        h_lu = team_news_summary.get("home_lineup") or []
        a_lu = team_news_summary.get("away_lineup") or []
        h_form = team_news_summary.get("home_formation")
        a_form = team_news_summary.get("away_formation")
        auto_h = (team_news_summary.get("auto_inj_pen_h") or 0.0) * 100.0
        auto_a = (team_news_summary.get("auto_inj_pen_a") or 0.0) * 100.0

        h_inj_txt = ", ".join(h_inj) if h_inj else "ဒဏ်ရာ/ပွဲပယ် စာရင်း မတွေ့ရှိပါ"
        a_inj_txt = ", ".join(a_inj) if a_inj else "ဒဏ်ရာ/ပွဲပယ် စာရင်း မတွေ့ရှိပါ"
        lines.append(
            f"* **ဒဏ်ရာ/ပွဲပယ်စာရင်း (Injuries):** {home_name} ({len(h_inj)} ဦး, Auto Penalty -{auto_h:.1f}%) — {h_inj_txt} | "
            f"{away_name} ({len(a_inj)} ဦး, Auto Penalty -{auto_a:.1f}%) — {a_inj_txt}။"
        )

        if h_lu or a_lu or h_form or a_form:
            h_lu_txt = f"({h_form}) " + ", ".join(h_lu[:11]) if h_lu else (h_form or "Lineup မထွက်သေးပါ")
            a_lu_txt = f"({a_form}) " + ", ".join(a_lu[:11]) if a_lu else (a_form or "Lineup မထွက်သေးပါ")
            lines.append(f"* **လူစာရင်း (Lineups):** {home_name} — {h_lu_txt} | {away_name} — {a_lu_txt}။")
        else:
            lines.append("* **လူစာရင်း (Lineups):** ပွဲမစမီ Starting XI စာရင်း မထွက်ရှိသေးပါ (သို့မဟုတ် Provider ဘက်မှ မပေးသေးပါ)။")
    elif live_fetched:
        lines.append("* Live Football API ကို Fetch လုပ်ခဲ့သော်လည်း ဤပွဲအတွက် Lineup သို့မဟုတ် Injury ဒေတာ မတွေ့ရှိသေးပါ။")
    else:
        lines.append("* Live Football API ကို Fetch မလုပ်ရသေးပါ။ ပွဲမတိုင်မီ Lineup နှင့် Injury စာရင်းများကို ကြည့်ရန် **Fetch Live Football API** ကို နှိပ်ပါ။")

    lines.append("")
    lines.append("*(မှတ်ချက် - ဤကိန်းဂဏန်းများသည် သင်္ချာမော်ဒယ် ခန့်မှန်းချက်များသာ ဖြစ်ပြီး ရာနှုန်းပြည့် သေချာမှု မဟုတ်ပါ။)*")
    return "\n".join(lines)


# -----------------------------
# Streamlit UI
# -----------------------------


def main() -> None:
    st.title("⚽ Football Prediction Dashboard V8.8")
    st.caption(f"Model: `{MODEL_VERSION}` • Whole-Number Myanmar Odds + Ref Tag, MMT Sessions & S1+SO Priority")

    with st.sidebar:
        st.header("🔑 API Keys")
        fd_key = st.text_input("football-data.org API Key", value=safe_secret("FOOTBALL_DATA_API_KEY"), type="password")
        odds_key = st.text_input("The Odds API Key", value=safe_secret("ODDS_API_KEY"), type="password")
        lfa_key = st.text_input("Live Football API Key", value=safe_secret("LIVE_FOOTBALL_API_KEY"), type="password")

        st.header("🏆 Competition & Season")
        league_name = st.selectbox("League", list(LEAGUES.keys()), index=0)
        season_year = st.selectbox(
            "Season (Matchday 1+)",
            options=[2026, 2025],
            index=0,
            format_func=lambda y: f"{y}-{y + 1} Season (MD 1+)",
        )
        days_ahead = st.slider("Upcoming window (days)", min_value=1, max_value=14, value=7)
        odds_regions = st.text_input("Odds regions", value="uk,eu,us")

        st.header("🌙 MMT Night-to-Morning & S1+SO")
        session_labels = [opt[0] for opt in SESSION_OPTIONS]
        session_map = {opt[0]: opt for opt in SESSION_OPTIONS}
        selected_session_label = st.selectbox(
            "Session Window (Day N Night + Day N+1 Morning)",
            session_labels,
            index=0,
        )
        _, session_start_wd, session_desc = session_map[selected_session_label]
        st.caption(session_desc)

        only_s1_so = st.checkbox(
            "S1 + SO စုံပွဲများသာ ပြရန် (Strong 1 & Strong O)",
            value=False,
            help="ရွေးချယ်ထားသော Session အတွင်း Strong 1 နှင့် Strong O နှစ်ခုလုံး စုံဖြစ်နေသော ပွဲများကိုသာ Priority စစ်ထုတ်ပြပါမည်။",
        )

        st.header("⚙️ Model & Calibration")
        attack_power = st.slider("Attacking power exponent", 0.40, 1.00, DEFAULT_ATTACK_POWER, 0.05)
        calibration_shrink = st.slider("Probability calibration shrink", 0.0, 0.45, DEFAULT_CALIBRATION_SHRINK, 0.02)
        odds_blend = st.slider("Blend with no-vig market prob", 0.0, 0.80, 0.25, 0.05)
        min_strong_prob = st.slider("Strong pick min probability", 0.55, 0.75, 0.62, 0.01)
        home_tac = st.slider("Home tactical/motivation adj", -3.0, 3.0, 0.0, 0.5)
        away_tac = st.slider("Away tactical/motivation adj", -3.0, 3.0, 0.0, 0.5)
        inj_pen_h = st.slider("Extra home injury penalty", 0.0, 0.35, 0.0, 0.02)
        inj_pen_a = st.slider("Extra away injury penalty", 0.0, 0.35, 0.0, 0.02)

        st.header("📈 Season Backtest Warmup")
        warmup_matches = st.slider(
            "Initial warmup matches (from MD 1)",
            min_value=5,
            max_value=30,
            value=10,
            step=5,
            help="ရာသီ Matchday 1 မှစ၍ အစပိုင်းပွဲအနည်းငယ်ကို အခြေခံထားပြီး ကျန်ပွဲစဉ်အားလုံးကို Backtest တွက်ချက်ပေးပါမည်။",
        )

    league_cfg = LEAGUES[league_name]
    comp_code = league_cfg["football_data"]
    sport_key = league_cfg["odds"]
    lfa_slug = league_cfg["lfa_league"]

    d_from, d_to, win_start, win_end = fixture_window(days_ahead)

    fixtures_raw, fix_err = fetch_fixtures(comp_code, fd_key, d_from, d_to)
    finished_raw, fin_err = fetch_finished_matches(comp_code, fd_key, season_year=season_year)
    standings, std_err = fetch_standings(comp_code, fd_key)

    if fix_err:
        st.error(f"Fixtures error: {fix_err}")
    if fin_err:
        st.warning(f"Finished matches warning: {fin_err}")
    if std_err:
        st.info(f"Standings info: {std_err}")

    upcoming = upcoming_only(fixtures_raw, win_start, win_end)
    if not upcoming:
        st.info("Selected window တွင် SCHEDULED / TIMED ပွဲစဉ်များ မတွေ့ရှိပါ။")
        return

    ratings_data = build_ratings_and_xg_stats(finished_raw, attack_power=attack_power)

    session_candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    s1_so_candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for m in upcoming:
        if not matches_night_to_morning_session(m.get("utcDate"), session_start_wd):
            continue
        h_n = m.get("homeTeam", {}).get("name", "Home")
        a_n = m.get("awayTeam", {}).get("name", "Away")
        dt_m = parse_datetime(m.get("utcDate"))
        pre_pred = predict_match(
            h_n,
            a_n,
            dt_m,
            ratings_data,
            home_tactical_adj=home_tac,
            away_tactical_adj=away_tac,
            odds_blend_weight=0.0,
            odds_parsed=None,
            injury_penalty_home=inj_pen_h,
            injury_penalty_away=inj_pen_a,
            calibration_shrink=calibration_shrink,
        )
        p_pre = pre_pred["probabilities"]
        is_s1_m = (p_pre["home_win"] >= p_pre["draw"]) and (p_pre["home_win"] >= p_pre["away_win"]) and (p_pre["home_win"] >= min_strong_prob)
        is_so_m = p_pre["over25"] >= min_strong_prob
        pre_pred["is_s1"] = is_s1_m
        pre_pred["is_so"] = is_so_m
        pre_pred["is_s1_and_so"] = is_s1_m and is_so_m

        session_candidates.append((m, pre_pred))
        if pre_pred["is_s1_and_so"]:
            s1_so_candidates.append((m, pre_pred))

    if only_s1_so:
        active_pairs = s1_so_candidates
    else:
        active_pairs = session_candidates

    if not active_pairs:
        if only_s1_so:
            st.warning(
                f"`{selected_session_label}` အတွင်း **S1 + SO စုံ** ဖြစ်နေသော ပွဲစဉ် လက်ရှိ မတွေ့ရှိပါ။ "
                "အခြား Session ကို ပြောင်းကြည့်နိုင်ပါသည် သို့မဟုတ် `S1 + SO စုံပွဲများသာ ပြရန်` ကို ဖြုတ်ကြည့်နိုင်ပါသည်။"
            )
        else:
            st.info(f"`{selected_session_label}` အတွင်း ပွဲစဉ်များ မတွေ့ရှိပါ။")
        return

    if s1_so_candidates:
        st.success(
            f"⭐ **Priority S1 + SO (`Strong 1` & `Strong O`) Watchlist ({len(s1_so_candidates)} ပွဲ):** "
            + " | ".join(
                f"{m.get('homeTeam', {}).get('name')} vs {m.get('awayTeam', {}).get('name')} "
                f"(H {pr['probabilities']['home_win']*100:.0f}% / O2.5 {pr['probabilities']['over25']*100:.0f}%)"
                for m, pr in s1_so_candidates
            )
        )

    fixture_labels: List[str] = []
    fixture_map: Dict[str, Dict[str, Any]] = {}
    for m, pr in active_pairs:
        h_n = m.get("homeTeam", {}).get("name", "Home")
        a_n = m.get("awayTeam", {}).get("name", "Away")
        dt_str = local_datetime(m.get("utcDate"))
        badge = " ⭐ [S1+SO]" if pr.get("is_s1_and_so") else (" 🟢 [SO]" if pr.get("is_so") else "")
        lbl = f"{h_n} vs {a_n} ({dt_str}){badge}"
        fixture_labels.append(lbl)
        fixture_map[lbl] = m

    selected_label = st.selectbox("Select Match", fixture_labels)
    match = fixture_map[selected_label]
    home_name = match.get("homeTeam", {}).get("name", "Home")
    away_name = match.get("awayTeam", {}).get("name", "Away")
    kickoff_dt = parse_datetime(match.get("utcDate"))
    utc_date_str = kickoff_dt.strftime("%Y-%m-%d") if kickoff_dt else utc_now().date().isoformat()
    local_date_str = kickoff_dt.astimezone(LOCAL_TZ).strftime("%Y-%m-%d") if kickoff_dt else utc_date_str

    odds_state_key = f"odds_fetched_{comp_code}"
    live_state_key = f"live_fetched_{comp_code}_{normalize_team(home_name)}_{normalize_team(away_name)}_{utc_date_str}"

    st.session_state.setdefault(odds_state_key, False)
    st.session_state.setdefault(live_state_key, False)

    max_md = max((m.get("matchday") or 0) for m in finished_raw) if finished_raw else 0
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    with col_btn1:
        if st.button("💹 Fetch Odds API", use_container_width=True):
            st.session_state[odds_state_key] = True
    with col_btn2:
        if st.button("🩺 Fetch Live Football API", use_container_width=True):
            st.session_state[live_state_key] = True
    with col_btn3:
        st.caption(
            f"Kickoff: **{local_datetime(match.get('utcDate'))}** (`{utc_date_str} UTC`) | "
            f"Season {season_year}-{season_year+1}: **{len(finished_raw)}** finished matches (MD 1–{max_md})"
        )

    odds_parsed: Dict[str, Any] = {
        "h2h_best": {},
        "h2h_market_probability": {},
        "totals25_best": {},
        "totals25_market_probability": {},
        "spread_samples": [],
        "total_samples": [],
        "bookmakers": 0,
        "last_update": None,
    }
    odds_fetched = bool(st.session_state.get(odds_state_key))
    if odds_fetched:
        odds_events, odds_err, remaining_req = fetch_global_odds(sport_key, odds_key, odds_regions)
        if odds_err:
            st.warning(f"Odds API: {odds_err}")
        else:
            ev = match_odds_event(home_name, away_name, odds_events)
            odds_parsed = parse_global_odds(ev, home_name, away_name)
            if remaining_req is not None:
                st.caption(f"Odds API requests remaining: `{remaining_req}` | Bookmakers: `{odds_parsed['bookmakers']}`")

    live_fetched = bool(st.session_state.get(live_state_key))
    team_news_raw: Dict[str, Any] = {"injuries": [], "lineups": [], "statistics": [], "errors": []}
    team_news_summary: Dict[str, Any] = {"has_data": False, "auto_inj_pen_h": 0.0, "auto_inj_pen_a": 0.0}
    if live_fetched:
        team_news_raw = fetch_live_football_team_news(
            lfa_key,
            lfa_slug,
            utc_date_str,
            local_date_str,
            home_name,
            away_name,
        )
        team_news_summary = summarize_team_news(team_news_raw, home_name, away_name)
        if team_news_summary.get("match_id"):
            st.caption(
                f"Live Football API matched: `match_id={team_news_summary['match_id']}` "
                f"(date `{team_news_summary.get('matched_date')}`)"
            )
        for err_msg in team_news_raw.get("errors", []):
            st.caption(f"Live Football API note: {err_msg}")

    effective_inj_h = clamp(inj_pen_h + (team_news_summary.get("auto_inj_pen_h") or 0.0), 0.0, 0.35)
    effective_inj_a = clamp(inj_pen_a + (team_news_summary.get("auto_inj_pen_a") or 0.0), 0.0, 0.35)

    model = predict_match(
        home_name,
        away_name,
        kickoff_dt,
        ratings_data,
        home_tactical_adj=home_tac,
        away_tactical_adj=away_tac,
        odds_blend_weight=odds_blend,
        odds_parsed=odds_parsed if odds_fetched else None,
        injury_penalty_home=effective_inj_h,
        injury_penalty_away=effective_inj_a,
        calibration_shrink=calibration_shrink,
    )
    myanmar_bundle = resolve_myanmar_odds_bundle(
        odds_parsed=odds_parsed,
        model=model,
        home_name=home_name,
        away_name=away_name,
        odds_fetched=odds_fetched,
    )
    value_bets = build_value_bets(model, odds_parsed) if odds_fetched else []
    backtest = run_auto_backtest(
        finished_raw,
        attack_power=attack_power,
        warmup_matches=warmup_matches,
        min_strong_prob=min_strong_prob,
        calibration_shrink=calibration_shrink,
    )

    p = model["probabilities"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"{home_name} Win", f"{p['home_win']*100:.1f}%", f"Elo {model['home_elo']:.0f}")
    m2.metric("Draw", f"{p['draw']*100:.1f}%")
    m3.metric(f"{away_name} Win", f"{p['away_win']*100:.1f}%", f"Elo {model['away_elo']:.0f}")
    m4.metric("Over 2.5 Goals", f"{p['over25']*100:.1f}%", f"xG {model['expected_total_goals']:.2f}")
    m5.metric("Under 2.5 Goals", f"{p['under25']*100:.1f}%", f"Exp GD {model['expected_gd']:+.2f}")

    # A. Whole-Number Myanmar Odds Conversion Table + Ref Tag
    st.subheader("🇲🇲 မြန်မာကြေး (Whole-Number Myanmar Odds + Ref)")
    body_fit = myanmar_bundle["body_fit"]
    goal_fit = myanmar_bundle["goal_fit"]
    ou_side_label = "Over (ဂိုးပေါ်)" if myanmar_bundle["ou_side"] == "over" else "Under (ဂိုးအောက်)"
    mm_rows = [
        [
            "ဘော်ဒီကြေး (Asian Handicap)",
            myanmar_bundle["body_display"],
            myanmar_bundle["body_source"],
            f"{body_fit['profit_prob']*100:.1f}% (Exp {body_fit['expected_payout']:+.1f}%)",
        ],
        [
            f"ဂိုးပေါင်းကြေး ({ou_side_label})",
            myanmar_bundle["goal_display"],
            myanmar_bundle["goal_source"],
            f"{goal_fit['profit_prob']*100:.1f}% (Exp {goal_fit['expected_payout']:+.1f}%)",
        ],
    ]
    render_html_table(
        ["ဈေးကွက် (Market)", "မြန်မာကြေး (Whole + Ref)", "ရင်းမြစ် (Source)", "ကြေးကိုက်နိုင်ခြေ (+0.1% ~ +100%)"],
        mm_rows,
    )

    analysis_md = build_detailed_burmese_analysis(
        home_name=home_name,
        away_name=away_name,
        model=model,
        odds_parsed=odds_parsed,
        value_bets=value_bets,
        myanmar_bundle=myanmar_bundle,
        team_news_summary=team_news_summary,
        odds_fetched=odds_fetched,
        live_fetched=live_fetched,
        min_strong_prob=min_strong_prob,
    )
    render_colored_markdown(analysis_md)

    st.divider()

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("🎯 Value Bet Finder")
        if odds_fetched and value_bets:
            df_vb = pd.DataFrame(value_bets).drop(columns=["key"])
            for col in ("Model probability", "No-vig market probability", "Edge", "Expected value"):
                df_vb[col] = df_vb[col].apply(lambda v: f"{v*100:+.1f}%" if pd.notna(v) else "—")
            df_vb["Best odds"] = df_vb["Best odds"].apply(lambda v: f"{v:.2f}")
            st.dataframe(df_vb, use_container_width=True, hide_index=True)
        else:
            st.info("Value Bet table ကြည့်ရန် **Fetch Odds API** ကို နှိပ်ပါ။")

        st.subheader("🔢 Top Exact Scores (Dixon-Coles)")
        df_scores = pd.DataFrame(
            [{"Score": sc, "Probability": f"{pr*100:.1f}%"} for sc, pr in model["top_scores"]]
        )
        st.dataframe(df_scores, use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("🩺 Lineups & Injury List")
        if live_fetched and team_news_summary.get("has_data"):
            st.markdown(f"**{home_name} Injuries:** {', '.join(team_news_summary['home_injuries']) or 'None'}")
            st.markdown(f"**{away_name} Injuries:** {', '.join(team_news_summary['away_injuries']) or 'None'}")
            st.markdown(
                f"**{home_name} Lineup ({team_news_summary.get('home_formation') or '—'}):** "
                f"{', '.join(team_news_summary['home_lineup']) or 'Not available'}"
            )
            st.markdown(
                f"**{away_name} Lineup ({team_news_summary.get('away_formation') or '—'}):** "
                f"{', '.join(team_news_summary['away_lineup']) or 'Not available'}"
            )
        else:
            st.info("Lineup နှင့် Injury စာရင်း ကြည့်ရန် **Fetch Live Football API** ကို နှိပ်ပါ။")

    st.divider()
    st.subheader(f"📈 LEAGUE PERFORMANCE ANALYTICS ({season_year}-{season_year+1} Season MD 1+)")
    if backtest.get("evaluated", 0) > 0:
        st.caption(
            f"{season_year}-{season_year+1} ရာသီ Matchday 1 မှစ၍ ကန်ပြီးသား စုစုပေါင်း **{backtest['total_season_matches']}** ပွဲအနက် "
            f"အစပိုင်း **{warmup_matches}** ပွဲကို အခြေခံထားပြီး ကျန်ပွဲစဉ် **{backtest['evaluated']}** ပွဲလုံးကို Whole-Number Myanmar Line + Ref ဖြင့် စစ်ဆေးတွက်ချက်ထားပါသည်။"
        )
        ana = backtest["analytics"]
        a1, a2, a3 = st.columns(3)

        with a1:
            st.markdown("**1×2 Accuracy Analysis**")
            render_html_table(
                ["Metric", "Result"],
                [[k, v] for k, v in ana["1x2"].items()],
            )

        with a2:
            st.markdown("**O/U Accuracy Analysis**")
            render_html_table(
                ["Metric", "Result"],
                [[k, v] for k, v in ana["ou"].items()],
            )

        with a3:
            st.markdown("**Model Quality**")
            render_html_table(
                ["Metric", "Result"],
                [[k, v] for k, v in ana["quality"].items()],
            )

        if backtest["rows"]:
            bt_cols = list(backtest["rows"][0].keys())
            bt_rows = [[str(r.get(col, "")) for col in bt_cols] for r in backtest["rows"]]
            render_html_table(bt_cols, bt_rows)
    else:
        st.info(
            f"{season_year}-{season_year+1} ရာသီ Matchday 1 မှစ၍ Finished Matches အလုံအလောက် မရှိသေးပါ "
            f"(လက်ရှိ {len(finished_raw)} ပွဲသာ တွေ့ရှိထားပါသည်)။"
        )


if __name__ == "__main__":
    main()
