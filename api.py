from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dataclasses import dataclass
from collections import defaultdict
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
import json
import os
import time
import re
import asyncio
from datetime import datetime, timezone
from dotenv import load_dotenv
from html import unescape
from html.parser import HTMLParser
from urllib.parse import (urlparse, parse_qs, parse_qsl, urlencode, urljoin,
                          urlunparse, quote)
import httpx
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Both clients are built on first use, not here.
#
# These were two plain constructor calls at import, and both raise when the key
# is missing or empty. So one absent variable stopped the module importing and
# took the entire service down — every endpoint, not merely the model whose key
# it was. During a credential rotation that is exactly the wrong failure: the
# minute a variable is briefly wrong is the minute the site goes dark, and the
# only trace is a stack trace in the deploy log.
#
# Built lazily, a missing credential costs one model, the audit says which, and
# everything else keeps serving.
_gemini: "genai.Client | None" = None
_openai: "AsyncOpenAI | None" = None


def _vertex_credentials():
    """Service-account credentials out of the JSON held in an env var.

    Google's libraries want a file path in GOOGLE_APPLICATION_CREDENTIALS, and a
    platform configured entirely through environment variables has nowhere to
    keep a file that survives a deploy. So the JSON travels as a string and is
    parsed here.

    None is a real answer, not a failure: on a host with workload identity or a
    genuine credentials file the library finds its own, and this should not
    stand in the way.
    """
    raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if not raw:
        return None
    from google.oauth2 import service_account
    return service_account.Credentials.from_service_account_info(
        json.loads(raw),
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )


def gemini_client() -> "genai.Client":
    """Gemini, through Vertex AI when configured and the Gemini API otherwise.

    Two backends because they bill from different tills. The Gemini API draws on
    a prepaid balance held in AI Studio; Vertex charges the ordinary Cloud
    billing account. Where AI Studio's balance cannot be topped up — that page
    is not offered in every country — Vertex is how the same models get paid for
    with a card that works.

    Which one is live is one variable, so going back is one variable too.
    """
    global _gemini
    if _gemini is None:
        if GEMINI_VERTEX:
            _gemini = genai.Client(vertexai=True,
                                   project=GOOGLE_CLOUD_PROJECT,
                                   location=GOOGLE_CLOUD_LOCATION,
                                   credentials=_vertex_credentials())
        else:
            _gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _gemini


def openai_client() -> AsyncOpenAI:
    global _openai
    if _openai is None:
        _openai = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _openai


# ─────────────────────────────────────────────────────────────────────────────
# Who is calling
#
# Every endpoint below spends money: model calls, or fetching arbitrary pages.
# None of them asked who was calling. The API URL sits in plain text in the
# site's JavaScript bundle, CORS does not apply to anything that is not a
# browser, and the one-audit limit was counted in the browser — so the limit was
# a request, not a rule, and the spend had no ceiling at all.
#
# A caller is identified by the access token Supabase already issues to anyone
# who signs in. The token is checked against Supabase rather than verified here,
# which costs one fast request and means there is no signing secret to keep: the
# two values below are the public URL and publishable key, the same pair that
# ships in the frontend.
#
# REQUIRE_AUTH exists so this can be deployed without a broken window. The API
# and the site deploy separately, and turning the check on before the site sends
# tokens would 401 every audit, including yours. Ship both, then set it to true.
# ─────────────────────────────────────────────────────────────────────────────

SUPABASE_URL = os.getenv("SUPABASE_URL", "https://djnvqoautxjyecfjuwhd.supabase.co").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "sb_publishable_kBgEq9htfHu_1_2Eon_3nQ_ZbNzIlqo")
REQUIRE_AUTH = os.getenv("REQUIRE_AUTH", "false").lower() == "true"
FREE_AUDIT_LIMIT = int(os.getenv("FREE_AUDIT_LIMIT", "1"))
# The default matters only where the variable is unset. If ADMIN_EMAILS exists
# in the environment it replaces this list entirely rather than adding to it —
# so an address added here and not there stays locked out, and the symptom is a
# quota error on an account the code says is exempt.
ADMIN_EMAILS = {e.strip().lower()
                for e in os.getenv("ADMIN_EMAILS",
                                   "anas.ovcharenko@gmail.com,"
                                   "anaovcharenko11@gmail.com,"
                                   "ovcharenko.working@gmail.com").split(",")
                if e.strip()}


@dataclass
class Caller:
    id: str
    email: str
    token: str

    @property
    def is_admin(self) -> bool:
        return self.email.lower() in ADMIN_EMAILS


async def _supabase_user(token: str) -> dict | None:
    """Ask Supabase who this token belongs to. None means it is not valid."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"{SUPABASE_URL}/auth/v1/user",
                headers={"Authorization": f"Bearer {token}", "apikey": SUPABASE_ANON_KEY},
            )
    except Exception as e:
        print(f"auth: could not reach Supabase: {e}")
        if REQUIRE_AUTH:
            # Unreachable is not the same as invalid, and with the check on, a
            # caller must not be let through on a network blip — this is a spend
            # control, so it fails closed.
            raise HTTPException(status_code=503, detail="Could not verify sign-in. Try again.")
        return None
    if r.status_code != 200:
        return None
    body = r.json()
    return body if body.get("id") else None


async def caller(authorization: str | None = Header(default=None)) -> Caller | None:
    """The signed-in user, or None when the check is off and none was established.

    REQUIRE_AUTH means one thing and only one: whether a request can be refused.
    With it off nothing is ever blocked, including when Supabase cannot be
    reached or the token is rejected — otherwise the flag meant to make the
    deploy window safe would itself be able to break the site during it.
    """
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token:
        if REQUIRE_AUTH:
            raise HTTPException(status_code=401, detail="Sign in to run this.")
        print("auth: anonymous call (REQUIRE_AUTH is off)")
        return None

    user = await _supabase_user(token)
    if not user:
        if REQUIRE_AUTH:
            # Wrong or expired either way; the client's move is the same.
            raise HTTPException(status_code=401,
                                detail="Your sign-in has expired. Sign in again.")
        print("auth: token present but not accepted (REQUIRE_AUTH is off)")
        return None
    return Caller(id=user["id"], email=user.get("email") or "", token=token)


# Keyword lookups are not free: two DataForSEO endpoints per call, about ten
# cents, billed whoever asked and however many phrases were in it. Until that is
# part of a plan somebody pays for, only the owner can spend it.
#
# One variable opens it later without a code change.
KEYWORDS_ADMIN_ONLY = os.getenv("KEYWORDS_ADMIN_ONLY", "true").lower() == "true"


async def admin_only(who: Caller | None = Depends(caller)) -> Caller | None:
    """Owner-only access to a paid endpoint.

    This deliberately fails closed where `caller` fails open. REQUIRE_AUTH is
    about whether a deploy window can refuse anybody, so with it off `caller`
    returns None rather than blocking — which is right for an audit and wrong
    here. If turning off a flag meant for a deploy window also opened a metered
    vendor endpoint to the internet, that flag would be a billing incident
    waiting to happen.

    So: no caller, or a caller who is not an admin, is refused either way.
    """
    if not KEYWORDS_ADMIN_ONLY:
        return who
    if who is None or not who.is_admin:
        raise HTTPException(status_code=403,
                            detail="Keyword research is not open yet.")
    return who


async def audits_run_by(who: Caller) -> int:
    """How many audits this account has already run.

    Counted here rather than in the browser, which could simply be told not to
    ask. Read with the caller's own token, so the row-level policy on `audits`
    does the scoping and no service key is involved.
    """
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(
            f"{SUPABASE_URL}/rest/v1/audits",
            params={"select": "id", "user_id": f"eq.{who.id}"},
            headers={"Authorization": f"Bearer {who.token}", "apikey": SUPABASE_ANON_KEY,
                     "Prefer": "count=exact", "Range": "0-0"},
        )
    if r.status_code >= 400:
        print(f"quota: count failed {r.status_code}: {r.text[:200]}")
        # Failing open here would make the limit optional for anyone who can
        # make this query fail.
        raise HTTPException(status_code=503, detail="Could not check your quota. Try again.")
    total = (r.headers.get("content-range") or "").split("/")[-1]
    return int(total) if total.isdigit() else 0


async def within_quota(who: Caller | None = Depends(caller)) -> Caller | None:
    """For the endpoint that starts a new audit. Admins are exempt."""
    if who is None or who.is_admin:
        return who
    used = await audits_run_by(who)
    if used >= FREE_AUDIT_LIMIT:
        raise HTTPException(
            status_code=402,
            detail=f"Free trial used ({used}/{FREE_AUDIT_LIMIT}). Upgrade to run more audits.")
    return who

class Competitor(BaseModel):
    name: str
    website: str = ""


class AuditRequest(BaseModel):
    brand: str
    # Legacy: names only. Kept so older clients keep working.
    competitors: list[str] = []
    # Preferred: name plus site. The site is what makes link matching exact
    # instead of guessing a domain from the name.
    competitor_list: list[Competitor] = []
    description: str = ""
    # Language is separate from country on purpose: a UK-targeted brand can
    # have a Russian-speaking audience, and one field cannot express that.
    language: str = ""
    # When present, these run INSTEAD of generated ones. Choosing "write my own"
    # means measuring exactly these, so topping them up would defeat it.
    custom_prompts: list[str] = []
    # These run IN ADDITION to whatever else the audit runs. Tracked prompts
    # arrive here: the point of tracking a query is to watch it alongside the
    # rest, not to replace the rest with it.
    extra_prompts: list[str] = []
    # Extending an audit re-uses the audit path for the added prompts only, and
    # the recommendations it would write for two prompts are both wrong and
    # paid for. The caller keeps the ones it already has.
    skip_recommendations: bool = False
    # The market being sold INTO, not where the company sits. A US company
    # targeting the UK should be measured on UK results, in English.
    country: str = "US"
    website: str = ""
    # How well known the brand is: "large", "mid" or "small". It decides how the
    # queries split between broad and long-tail, because a mid-size brand cannot
    # place in a broad comparison however good its site is. Blank falls back to
    # DEFAULT_BRAND_SIZE, so an older client that omits it keeps working.
    brand_size: str = ""
    # Which models to run for THIS audit, e.g. ["chatgpt"]. Empty means every
    # model switched on globally, so a client that does not send the field keeps
    # its old behaviour. This narrows what runs; it never enables anything,
    # because enabling a model is a billing decision, not a per-audit one.
    models: list[str] = []
    # How many prompts to generate. Absent means the server's default, so an
    # older client keeps its old behaviour; whatever is asked for is capped at
    # PROMPT_COUNT_MAX, because a request that names its own count names its
    # own bill. Ignored when the client sends its own prompts.
    prompt_count: int | None = None

def extract_urls(text: str) -> list[str]:
    pattern = r'https?://[^\s\)\]\,\"\'<>]+'
    urls = re.findall(pattern, text)
    cleaned = []
    for url in urls:
        url = url.rstrip('.,;:')
        if len(url) > 10:
            cleaned.append(url)
    return cleaned

# Parameters that identify where a visitor came from, not which page they are
# on. OpenAI appends utm_source=openai to everything it cites, HubSpot sites add
# hsLang, and the rest are the usual ad and social trackers. Left in, they split
# one page into several sources: an audit had the same FAQ twice, once at 1
# citation and once at 4, because one copy of the link carried hsLang.
_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "utm_name", "hslang", "fbclid", "gclid", "yclid", "msclkid",
    "mc_cid", "mc_eid", "igshid", "si", "ref_src", "spm", "_ga",
}

# Hosts that are a way to a source rather than one. A search results page is
# not something a brand can appear "on" in any sense this audit means.
_SEARCH_HOSTS = ("google.", "bing.com", "duckduckgo.com", "yandex.",
                 "search.brave.com", "ecosia.org", "baidu.com")


def is_search_page(url: str) -> bool:
    try:
        u = urlparse(url)
    except Exception:
        return False
    host = u.netloc.lower().replace("www.", "")
    if not any(host.startswith(h) or host == h.rstrip(".") for h in _SEARCH_HOSTS):
        return False
    # The host alone is not enough: news.google.com carries real articles, and
    # a Google Doc is a page someone wrote. Only the search paths are dropped.
    return u.path.rstrip("/") in ("", "/search", "/webhp", "/images", "/imghp")


# Furniture from the results block, cited as though it were reading.
#
# An AI Overview carries thumbnails, map pins and the viewer Google opens its
# own panels in. They arrive in the same list as the articles, and an audit
# that counts them says the model "read" a 192-pixel JPEG and a driving
# direction. Nobody can write for them, nobody can be mentioned on them, and a
# link-building list containing them is a list the reader stops trusting.
_NOT_A_PAGE = (
    "googleusercontent.com",        # thumbnails served with the overview
    "gstatic.com",
    "ggpht.com",
    # The same thing on Yandex's side: its image CDN and its static assets.
    # Found by a test rather than by a customer, which is the only reason this
    # line reads as foresight.
    "avatars.mds.yandex.net",
    "yastatic.net",
    "mc.yandex.ru",                 # the counter, not a document
)
_NOT_A_PAGE_PATHS = ("/maps", "/searchviewer", "/imgres", "/travel", "/shopping")


def is_not_a_page(url: str) -> bool:
    try:
        u = urlparse(url)
    except Exception:
        return False
    host = u.netloc.lower().replace("www.", "")
    if any(host.endswith(h) for h in _NOT_A_PAGE):
        return True
    return (host.endswith("google.com")
            and any(u.path.startswith(p) for p in _NOT_A_PAGE_PATHS))


def is_redirect_url(url: str) -> bool:
    """A wrapper Google hands out in place of the page it points at.

    Gemini's grounding metadata returns vertexaisearch.cloud.google.com links,
    and search results arrive as google.com/goto?url=<blob>. Both resolve to a
    real page, and neither is one: stored as they came, every such citation
    reports its domain as google.com, which is how an audit ends up with
    twenty "sources" on a domain nobody writes anything on.
    """
    try:
        u = urlparse(url)
    except Exception:
        return False
    host = u.netloc.lower()
    return (host.endswith("vertexaisearch.cloud.google.com")
            or (host.endswith("google.com") and u.path.startswith("/goto")))


def clean_source_url(url: str) -> str:
    """One spelling per page: no fragment, no tracking, no trailing slash.

    Remaining parameters are kept and sorted. They are kept because plenty of
    sites put the article id in one; sorted because ?a=1&b=2 and ?b=2&a=1 are
    the same page and should not be two rows in a table of sources.
    """
    try:
        u = urlparse(url)
    except Exception:
        return url
    kept = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True)
            if k.lower() not in _TRACKING_PARAMS]
    query = urlencode(sorted(kept))
    path = u.path.rstrip("/")
    return urlunparse((u.scheme, u.netloc, path, "", query, ""))


async def resolve_redirects(urls: set[str]) -> dict[str, str]:
    """Follow the wrappers once each, and return what they point at.

    A HEAD first, because the body is not wanted here — the page itself is
    read later, by the source check, and only for the handful the user asks
    about.

    Then a GET for whatever HEAD could not place. Google answers HEAD on
    `/goto` with a 200 and no redirect, so a HEAD-only pass left most of them
    unresolved: one audit kept forty-six, and an answer's source list read
    "google.com/goto" twelve times over. The blob after `url=` cannot be
    decoded instead — it is field 2 of a protobuf whose bytes are encrypted
    behind the same `01c42245d7` header every time, with no plaintext in it.
    Following the link is the only way to learn where it goes.

    A wrapper that will not resolve keeps its own URL rather than being
    dropped: a citation we cannot name is still a citation, and the interface
    counts it without pretending to name it.
    """
    targets = [u for u in urls if is_redirect_url(u)]
    if not targets:
        return {}
    out: dict[str, str] = {}
    sem = asyncio.Semaphore(10)

    async def one(client, url: str) -> None:
        async with sem:
            for fetch in (client.head, client.get):
                try:
                    r = await fetch(url, follow_redirects=True, timeout=10)
                    final = str(r.url)
                    if final and not is_redirect_url(final):
                        out[url] = final
                        return
                except Exception:
                    continue

    async with httpx.AsyncClient(headers={"User-Agent": SOURCE_BROWSER_UA}) as client:
        await asyncio.gather(*[one(client, u) for u in targets])
    print(f"  resolved {len(out)}/{len(targets)} redirect link(s) to real pages")
    return out


def extract_domain(url: str) -> str:
    try:
        domain = re.sub(r'https?://', '', url)
        domain = domain.split('/')[0]
        domain = re.sub(r'^www\.', '', domain)
        return domain
    except Exception:
        return url

_SEPARATORS = " \t\n\r-_./\\"


def _strip_separators(text: str) -> tuple[str, list[int]]:
    """Return the text without separators, plus a map back to original indexes.

    Keeping the map is what lets us drop separators for matching and still test
    word boundaries against the real text.
    """
    out, index_map = [], []
    for i, ch in enumerate(text):
        if ch not in _SEPARATORS:
            out.append(ch.lower())
            index_map.append(i)
    return "".join(out), index_map


def _brand_tokens(name: str) -> list[str]:
    """A brand name as lowercase word tokens, punctuation dropped."""
    return [t for t in re.split(r"[^0-9a-z]+", (name or "").lower()) if t]


def same_brand(a: str, b: str) -> bool:
    """Are these two names the same brand written differently?

    Models do not quote a brand the way a form does. An audit of Battle Start
    came back having "discovered" BATTLE START Arena as a company nobody had
    asked about, so the brand ran against itself: its own row in share of
    voice, and — worse — prompts where it was the only name mentioned filed
    under "someone was named and it was not you". Visibility it had earned,
    scored as a loss.

    Two rules, and no more. Identical once separators go, which is what
    `brand_in_text` already relies on, so "SetLoyalty" and "Set-Loyalty" are
    one brand. Or one name's words open the other's: "Battle Start" against
    "BATTLE START Arena".

    The second rule needs at least two words. A single word swallows too much:
    this same run discovered "Meta Quest 3S 256GB", and a client tracking
    "Meta" should get the company, not a headset SKU. Trading a missed merge
    for a wrong one is the right way round — a brand listed twice is visible
    and fixable, a brand merged into a product is neither.
    """
    if not a or not b:
        return False
    if _strip_separators(a)[0] == _strip_separators(b)[0]:
        return True
    ta, tb = _brand_tokens(a), _brand_tokens(b)
    if not ta or not tb:
        return False
    short, long = sorted((ta, tb), key=len)
    if len(short) < 2:
        return False
    return long[:len(short)] == short


def extends_brand(longer: str, shorter: str) -> bool:
    """Is `longer` the same name as `shorter` with a qualifier on the end?

    The gap `same_brand` leaves open on purpose. That one must decide between
    two names with only the names in hand, so it refuses to let a single word
    swallow anything — otherwise a client tracking "Meta" would be handed a
    headset SKU as their own visibility.

    This one is for the case where we already know the shorter name is in play:
    the models used it themselves, or the client tracks it. "ANVIO" and "ANVIO
    VR" both came back from one run and took a row each, splitting the share of
    one business in half; so did "WARPOINT" and "WARPOINT Subscription". When
    the shorter form is already there, the longer one is a qualifier on it far
    more often than it is a second business, and the caller must only ever
    collapse towards the shorter — `brand_in_text("ANVIO")` matches every
    answer "ANVIO VR" matched and some it did not, so nothing is lost by
    keeping the short one and everything is lost by keeping the long one.

    Two extra words at most. "Amazon" standing next to "Amazon Elastic Compute
    Cloud" is a different claim from "ANVIO" next to "ANVIO VR".

    What this still gets wrong: a parent company named alongside its product,
    "Apple" and "Apple Music" in a streaming audit. The count stays right — the
    two were one business all along — but the row reads "Apple" where the
    market says "Apple Music". A label that is too general beats a share split
    across two rows, which is wrong in a way nobody can see.
    """
    tl, ts = _brand_tokens(longer), _brand_tokens(shorter)
    if not tl or not ts or len(tl) <= len(ts):
        return False
    if tl[:len(ts)] != ts:
        return False
    return len(tl) - len(ts) <= 2


def collapse_variants(names: list[str], present: list[str]) -> list[str]:
    """Drop names that are a qualifier on a name already in play.

    `present` is what we know is real before looking: the audited brand and the
    competitors the client tracks. Names are then considered shortest first, so
    a list arriving as ["ANVIO VR", "ANVIO"] collapses the same way as one
    arriving the other way round — the model's output order is not evidence
    about which form is the business.
    """
    kept: list[str] = []
    anchors = [p for p in present if p]
    for name in sorted(names, key=lambda n: (len(_brand_tokens(n)), len(n))):
        if any(extends_brand(name, a) for a in anchors + kept):
            continue
        kept.append(name)
    # Back into the order they came in, so the caller's list looks untouched
    # apart from what left it.
    order = {n: i for i, n in enumerate(names)}
    return sorted(kept, key=lambda n: order[n])


def brand_in_text(text: str, name: str) -> bool:
    """Does this brand appear in this text, however either side spells it?

    Models write the same brand as "Set Loyalty", "SetLoyalty" or "Set-Loyalty"
    depending on the sentence, and users type it either way in the form. Matching
    the literal string reported zero visibility for brands that were in fact
    named. Separators are ignored on both sides; word boundaries are still
    checked against the original text so "Peec" does not match "Peecock".
    """
    if not name or not text:
        return False
    flat_name, _ = _strip_separators(name)
    if not flat_name:
        return False
    flat_text, index_map = _strip_separators(text)

    pos = flat_text.find(flat_name)
    while pos != -1:
        start_i = index_map[pos]
        end_i = index_map[pos + len(flat_name) - 1]
        before = text[start_i - 1] if start_i > 0 else ""
        after = text[end_i + 1] if end_i + 1 < len(text) else ""
        if not before.isalnum() and not after.isalnum():
            return True
        pos = flat_text.find(flat_name, pos + 1)
    return False


def extract_brand_from_url(url: str) -> str:
    domain = re.sub(r'https?://', '', url)
    domain = domain.split('/')[0]
    domain = re.sub(r'^www\.', '', domain)
    parts = domain.split('.')
    name = parts[0]
    for prefix in ['try', 'use', 'app', 'my']:
        if name.lower().startswith(prefix) and len(name) > len(prefix) + 2:
            name = name[len(prefix):]
            break
    return name.capitalize()

def name_to_slug(name: str) -> str:
    """Best-effort slug for matching a brand/competitor name against a domain
    when we don't have their real website (e.g. 'Notion HQ' -> 'notionhq')."""
    return re.sub(r'[^a-z0-9]', '', name.lower())

def url_matches_name(url: str, domain_hint: str, name: str) -> bool:
    """True if url's domain is (or looks like) the given site.
    domain_hint: a known domain (from a real website URL), checked first — reliable.
    name: fallback slug match against the domain — best-effort, used only if no domain_hint."""
    domain = extract_domain(url).lower()
    if domain_hint:
        domain_hint = domain_hint.lower().lstrip('www.')
        return domain == domain_hint or domain.endswith('.' + domain_hint) or domain_hint.endswith('.' + domain)
    slug = name_to_slug(name)
    return bool(slug) and slug in re.sub(r'[^a-z0-9]', '', domain)

def join_list(items: list[str], conj: str = "or") -> str:
    """"title, H1 or meta description". The conjunction is the caller's to choose,
    because these lists sit inside sentences of opposite polarity: "not in the
    title, H1 or meta description" needs "or", while "missing from the H1 and the
    meta description" needs "and"."""
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


def split_sources(text: str) -> tuple[str, list[str]]:
    """The URLs the model actually cited, separated from the prose.

    We append them ourselves (search_openai) so that link extraction sees every
    source and not only the ones the model inlined. They used to be dropped on the
    way to the screen, which left the one question a reader has - why was someone
    else named and not me - answerable only by the CITED chips, which say nothing
    about where the answer came from. Kept out of the answer body deliberately:
    `discovered_brands` matches brand names against the answer text, and a bare
    URL containing a brand's domain would otherwise read as a mention."""
    if not text:
        return "", []
    parts = re.split(r'\n\nSources: ', text, maxsplit=1)
    body = parts[0].strip()
    urls = parts[1].split() if len(parts) > 1 else []
    return body, list(dict.fromkeys(u for u in urls if u.startswith("http")))


# Per stored answer. Fifty prompts across nine engines is 450 answers in one
# row, so this is the one number standing between a readable export and a
# payload nobody wants to load. Most answers are well under it; the cap exists
# for the rare essay, not the typical reply.
ANSWER_LIMIT = int(os.getenv("ANSWER_LIMIT", "12000"))


def trim_answer(text: str, limit: int = ANSWER_LIMIT) -> str:
    """Keep the real AI answer, capped so a multi-prompt audit doesn't balloon
    the payload. Cuts on a line boundary because these answers are markdown -
    slicing mid-table leaves a broken table on screen.

    The cap was 3000 when an answer was only ever rendered on screen, where
    nobody reads further than that. Answers are now exported and read whole,
    and at 3000 the long analytical ones arrived ending in an ellipsis, which
    is the export quietly lying about what the model said."""
    if not text:
        return ""
    text, _ = split_sources(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    nl = cut.rfind("\n")
    if nl > limit * 0.5:
        cut = cut[:nl]
    return cut.rstrip() + "\n\n…"

def unique_domains(urls: list[str]) -> list[str]:
    seen = []
    for u in urls:
        d = extract_domain(u)
        if d and d not in seen:
            seen.append(d)
    return seen[:6]

QUOTE_LIMIT = 160


def find_mention_sentence(text: str, brand: str) -> str:
    """One short sentence naming the brand, for the 'what AI says' preview.

    Three things this has to get right, and it got none of them:

    The models answer in markdown, so the sentence arrives carrying `**` and
    sometimes a heading marker. Those were passed straight through to a card
    that renders plain text, which put literal asterisks on screen.

    240 characters is a paragraph, not a quote, in a card meant to be glanced
    at.

    And the cut was blind — `s[:237]` lands wherever it lands, which produced
    "операционной инфрастр...". Breaking at the last space costs a few
    characters and reads like a sentence that was trimmed rather than one that
    was damaged.
    """
    if not text:
        return ""
    for s in re.split(r'(?<=[.!?])\s+', text):
        if brand.lower() not in s.lower():
            continue
        s = re.sub(r'^[-*]\s+', '', s.strip())      # a bullet marker opening it
        s = re.sub(r'#{1,6}\s+', '', s)             # a heading that ran on
        s = s.replace("**", "").replace("`", "")
        # Collapsed last, and not only trimmed at the ends: removing a heading
        # marker leaves the newline that followed it sitting inside the quote,
        # which renders as a gap in the middle of a line.
        s = re.sub(r'\s+', ' ', s).strip()
        if len(s) <= QUOTE_LIMIT:
            return s
        cut = s[:QUOTE_LIMIT]
        # rsplit rather than a fixed index: never mid-word. The guard is for a
        # sentence with no space in its first 160 characters, where there is
        # no good break and the hard cut is the honest answer.
        space = cut.rfind(" ")
        return (cut[:space] if space > QUOTE_LIMIT // 2 else cut).rstrip(" ,;:—-") + "…"
    return ""

async def fetch_site_text(url: str) -> tuple[str, str]:
    """Return (text, reason). Exactly one is non-empty.

    The old version read only <title> and a meta tag, which for a small brand is
    often just the brand name again - enough to identify nothing. Reading the
    page body is what actually reveals what the company sells.
    """
    if not url:
        return "", "no website given"
    if not url.startswith("http"):
        url = "https://" + url

    try:
        import httpx
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            r = await client.get(url, headers={"User-Agent": SOURCE_BROWSER_UA})
    except Exception as exc:
        return "", f"could not reach the site ({type(exc).__name__})"

    if r.status_code != 200:
        return "", f"the site returned {r.status_code}"

    parser = _PageText()
    try:
        parser.feed(r.text)
    except Exception:
        return "", "the page markup could not be parsed"

    text = parser.text()
    if len(text) < 200:
        return "", ("the page has almost no readable text - it is most likely "
                    "rendered by JavaScript")
    return text[:6000], ""


# Which language buyers in this market actually type. Prompts generated in the
# wrong language measure a market the client does not sell in.
MARKET_LANGUAGES = {
    "US": "English", "GB": "English", "CA": "English", "AU": "English",
    "IE": "English", "NZ": "English", "IN": "English", "SG": "English",
    "RU": "Russian", "BY": "Russian", "KZ": "Russian",
    "DE": "German", "AT": "German", "CH": "German",
    "FR": "French", "BE": "French",
    "ES": "Spanish", "MX": "Spanish", "AR": "Spanish",
    "IT": "Italian", "PT": "Portuguese", "BR": "Portuguese",
    "NL": "Dutch", "PL": "Polish", "TR": "Turkish",
    "JP": "Japanese", "KR": "Korean", "CN": "Chinese",
    "UA": "Ukrainian", "SE": "Swedish", "NO": "Norwegian", "DK": "Danish",
}


def market_language(country: str) -> str:
    return MARKET_LANGUAGES.get((country or "US").upper(), "English")


PROMPT_COUNT = int(os.getenv("PROMPT_COUNT", "20"))

# The most a request may ask for, whatever it asks for.
#
# The count used to be PROMPT_COUNT and nothing else: a global number, the
# same for every account, and deaf to the request. The interface had just
# been taught to allow fifty hand-written prompts for some accounts and
# twenty for the rest, and generated prompts quietly ignored all of it — ask
# for fifty, get twenty, with the download as the first place anyone found
# out.
#
# A client that names its own count is a client that names its own bill, so
# the server keeps a ceiling. It bounds typed prompts too: the interface's
# limit is a courtesy to the person typing, not a control, and nothing
# stopped a request carrying five hundred.
PROMPT_COUNT_MAX = int(os.getenv("PROMPT_COUNT_MAX", "50"))


def wanted_prompt_count(asked: int | None) -> int:
    """How many prompts to generate: what was asked for, within reason."""
    if not asked or asked < 1:
        return PROMPT_COUNT
    return min(asked, PROMPT_COUNT_MAX)


# Every prompt costs money, so hand-written lists get a ceiling too. It
# defaults to the same number as generated ones rather than a second literal:
# this one was 20 while the interface was raised to 50, so fifty typed
# prompts were accepted by the form, sent, and silently sliced back to twenty
# — discovered in a downloaded file, which is the worst place to find out
# that half of what you asked for was never measured.
MAX_CUSTOM_PROMPTS = int(os.getenv("MAX_CUSTOM_PROMPTS", str(PROMPT_COUNT_MAX)))
# Added prompts cost the same per run as generated ones, so they get a ceiling
# of their own rather than borrowing the one above.
MAX_EXTRA_PROMPTS = int(os.getenv("MAX_EXTRA_PROMPTS", "20"))
# Cap answer length. NOTE: on reasoning models this budget also covers internal
# reasoning tokens, so setting it too low returns an EMPTY answer with no error.
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "2500"))

# How many cited pages to keep. This was ten, back when a record stood for a
# whole domain; now that each one is a page, ten would be two or three sites.
# The ceiling is on the stored list, not on the pages the browser later fetches
# to check — that is a separate and much more expensive budget, kept on its own
# side in the panel that spends it.
MAX_CITED_PAGES = int(os.getenv("MAX_CITED_PAGES", "60"))

MODEL_ERRORS: dict[str, str] = {}

# Why a model failed, counted, and not erased by a later success.
#
# MODEL_ERRORS holds one string per model, written by whichever prompt finished
# last and cleared by any prompt that worked. With ten prompts running at once
# that makes it a lottery, and it lost a real finding twice: Perplexity answered
# one prompt in ten, the one success popped the key, and the audit reported nine
# silent prompts with no reason attached to any of them. A tally cannot be
# cleared by good news.
MODEL_FAILURES: dict[str, dict[str, int]] = {}

# Models left out of this run because they do not reach the market, and the
# reason to show instead of "not selected". Separate from MODEL_ERRORS because
# this is not a failure: nothing broke, nothing was retried, and nothing will
# be fixed by running it again. It is a boundary of the product, and the only
# wrong thing to do with it is leave it unsaid.
MODEL_OFF_MARKET: dict[str, str] = {}

# The sub-questions Yandex rewrote each prompt into, keyed by prompt.
#
# Query fan-out, which every engine does and only this one reports back. It is
# the list of questions a page actually has to answer in order to be found,
# which is worth more to a customer than most of what this audit measures, and
# it arrives free alongside the answer.
YANDEX_QUERIES: dict[str, list[str]] = {}


def note_failure(model: str, reason: str) -> None:
    MODEL_FAILURES.setdefault(model, {})
    MODEL_FAILURES[model][reason] = MODEL_FAILURES[model].get(reason, 0) + 1


def failure_summary(model: str) -> str:
    """"9 x rate limited (429), 1 x timeout" — what actually went wrong, and
    how often. The count is the part that tells a one-off from a wall."""
    counts = MODEL_FAILURES.get(model) or {}
    if not counts:
        return ""
    return ", ".join(f"{n} x {reason}" for reason, n
                     in sorted(counts.items(), key=lambda kv: -kv[1]))


def model_error(model: str, ran: bool) -> str | None:
    """What to show against a model, counting the prompts it dropped.

    A model that answered some prompts and failed others used to arrive here
    with nothing: the successes cleared the single error slot. So "answered 1
    of 10" reached the screen as a bare gap with no cause, and the cause was a
    rate limit the whole time.
    """
    if not ran:
        # Checked before "not selected", because they are different facts and
        # only one of them is the customer's doing. A market this engine does
        # not reach is a limit of the product; a model the customer switched
        # off is a choice they made. Reporting the first as the second invites
        # them to look for a toggle that does not exist.
        if model in MODEL_OFF_MARKET:
            return MODEL_OFF_MARKET[model]
        return "not selected for this audit"
    last, tally = MODEL_ERRORS.get(model), failure_summary(model)
    if last and tally:
        return f"{tally} - last: {last}"
    return last or tally or None

# Prompts where the thing being measured turned out not to exist — as opposed
# to existing and going unmeasured. Model -> the prompts it found nothing at.
#
# Only AI Overviews can be in here, and only because it is not a model: it is a
# block on a Google results page, and Google draws that block for some queries
# and not others. A local query gets a map instead, a navigational one gets the
# site, and plenty get nothing at all.
#
# Both outcomes reach the row as an empty answer, which made them one fact on
# screen when they are opposites. "Checked, and there was no overview" says
# nobody is cited there — not this brand, not any competitor — and that is a
# finding about the market worth more than most of the measurements around it.
# "Could not check" says nothing about anything. Keeping them apart is what
# lets the report state the first instead of apologising for the second.
MODEL_ABSENT: dict[str, set[str]] = {}

# gpt-4o-search-preview was shut down on 2026-07-23. Web search now runs through
# the Responses API web_search tool on a standard model. Override with env vars
# if these names change again.
OPENAI_SEARCH_MODEL = os.getenv("OPENAI_SEARCH_MODEL", "gpt-5.6-luna")
OPENAI_SEARCH_FALLBACKS = ["gpt-5.6-terra", "gpt-5.6", "gpt-4.1"]
OPENAI_UTILITY_MODEL = os.getenv("OPENAI_UTILITY_MODEL", "gpt-5.6-luna")
OPENAI_UTILITY_FALLBACKS = ["gpt-5-nano", "gpt-4.1-mini"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "2500"))
# Vertex AI as the other way to reach the same models. Off unless asked for, so
# a deploy that says nothing keeps the Gemini API path it already had.
GEMINI_VERTEX = os.getenv("GEMINI_VERTEX", "false").lower() == "true"
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
# "global" rather than a named region: Gemini is served there, and it spares us
# guessing which region carries which model this month.
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")

# The switch now checks that the backend it would use is actually configured,
# the way Perplexity's and DeepSeek's do. It did not, and the difference showed:
# with a dead key Gemini stayed "on" and failed once per prompt, so the status
# read "error" when the honest word was "off". A switch that cannot see its own
# credential is a switch that lies about what the audit measured.
GEMINI_ENABLED = (os.getenv("GEMINI_ENABLED", "false").lower() == "true"
                  and bool(GOOGLE_CLOUD_PROJECT if GEMINI_VERTEX
                           else os.getenv("GEMINI_API_KEY", "")))

# Perplexity. `sonar` is the cheap grounded model: a request fee plus tokens,
# roughly $0.007 an answer, so a 50-prompt audit costs about 35 cents. It always
# searches, which is why it belongs in the visibility score at all.
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY", "")
PERPLEXITY_MODEL = os.getenv("PERPLEXITY_MODEL", "sonar")
PERPLEXITY_ENABLED = (os.getenv("PERPLEXITY_ENABLED", "false").lower() == "true"
                      and bool(PERPLEXITY_API_KEY))

# DeepSeek. Its Responses endpoint runs the search on DeepSeek's own servers, so
# there is no second vendor to wire up. Deliberately no fallback to
# /chat/completions: that endpoint answers from memory, which measures what the
# model remembers rather than what it tells someone asking today — a different
# quantity wearing the same label.
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
# `deepseek-flash` is the model DeepSeek's own web-tools guide tells you to use
# with the search tool. The previous default, `deepseek-v4-flash`, was a name
# this codebase invented from the version number.
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
DEEPSEEK_ENABLED = (os.getenv("DEEPSEEK_ENABLED", "false").lower() == "true"
                    and bool(DEEPSEEK_API_KEY))

# Claude, through the Messages API with Anthropic's own web_search tool.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Sonnet rather than the cheapest tier, on purpose. The tab will say "Claude",
# and nobody opening the Claude app is served the cheap tier. The Gemini tab
# already makes exactly that claim — it says "Gemini" and measures
# gemini-3.1-flash-lite — and it is on the list to fix, so this one does not
# get to repeat it on its first day. The saving would have been small anyway:
# on the ChatGPT leg about 78% of the cost is the flat per-search fee rather
# than tokens, and Anthropic charges the same $10 per 1,000 searches.
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

# Every search is billed whether or not it changed the answer, so the model
# does not get to decide how many to run. Three bounds one prompt at three
# times the per-search fee, which is what makes the cost of a run predictable
# from the prompt count — the same property the rest of the audit relies on.
CLAUDE_MAX_SEARCHES = int(os.getenv("CLAUDE_MAX_SEARCHES", "3"))

# Room to finish the answer. 2048 was the first number I typed and it was
# wrong: a Russian audit returned `3 x answer incomplete
# (stop_reason=max_tokens)` for three prompts out of three, while ChatGPT and
# DeepSeek answered the same questions at several times that length. An
# analytical answer with a worked formula in it does not fit in 2048 tokens,
# and the ceiling was being read as the model declining to speak.
#
# Output tokens are billed, but they are not what this leg costs: the flat
# $10 per 1,000 searches dominates, so a generous ceiling is close to free
# and a mean one throws away whole prompts.
CLAUDE_MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "8192"))

# The basic tool version. The later ones add dynamic filtering and response
# inclusion, neither of which a measurement needs, and each newer string is a
# newer contract that can move under us.
CLAUDE_SEARCH_TOOL = os.getenv("CLAUDE_SEARCH_TOOL", "web_search_20250305")
CLAUDE_TIMEOUT = int(os.getenv("CLAUDE_TIMEOUT", "120"))

# Unlike Perplexity and Yandex, the binding limit here is not how often a
# request may START but how many may be in flight: Anthropic reserves the
# declared max_tokens of every open request against the per-minute output
# budget. At 8192 tokens a request, fifty prompts leaving together claim four
# hundred thousand output tokens before a word is written, and the half that
# arrive late are refused. So this one is a gate on concurrency, not a pace.
CLAUDE_CONCURRENCY = int(os.getenv("CLAUDE_CONCURRENCY", "4"))
CLAUDE_RETRIES = int(os.getenv("CLAUDE_RETRIES", "4"))
ANTHROPIC_VERSION = "2023-06-01"
CLAUDE_ENABLED = (os.getenv("CLAUDE_ENABLED", "false").lower() == "true"
                  and bool(ANTHROPIC_API_KEY))

# Google's AI Overviews. Google publishes no API for them, so this goes through
# DataForSEO, which runs the search and parses the block. Two consequences worth
# knowing before reading the numbers:
#   - it costs about $0.004 a prompt, unlike the models;
#   - Google shows an AI Overview for only some queries, so a prompt can come
#     back with nothing. That is "no overview existed", not "you were not named",
#     and it drops out of the denominator rather than counting against the brand.
DATAFORSEO_LOGIN = os.getenv("DATAFORSEO_LOGIN", "")
DATAFORSEO_PASSWORD = os.getenv("DATAFORSEO_PASSWORD", "")
AI_OVERVIEW_ENABLED = (os.getenv("AI_OVERVIEW_ENABLED", "false").lower() == "true"
                       and bool(DATAFORSEO_LOGIN) and bool(DATAFORSEO_PASSWORD))

# A second SERP vendor, for the markets the first one does not sell.
#
# DataForSEO dropped Russia and Belarus, so AI Overview could not be measured
# there at all — not because Google stops drawing the block (it draws one for
# Cuba, Iran and mainland China excepted) but because our supplier stopped
# selling the country. A measurement that disappears when a vendor changes its
# commercial footprint was never measuring the market.
#
# Used ONLY where DataForSEO cannot answer. Every market it does sell keeps
# going through it, byte for byte, because two vendors parsing the same block
# are two methods, and swapping methods under an existing trend line would
# move numbers for a reason that has nothing to do with the brand.
BRIGHTDATA_API_KEY = os.getenv("BRIGHTDATA_API_KEY", "")
BRIGHTDATA_ZONE = os.getenv("BRIGHTDATA_ZONE", "serp_api1")
BRIGHTDATA_TIMEOUT = int(os.getenv("BRIGHTDATA_TIMEOUT", "90"))
BRIGHTDATA_ENABLED = (os.getenv("BRIGHTDATA_ENABLED", "false").lower() == "true"
                      and bool(BRIGHTDATA_API_KEY) and bool(BRIGHTDATA_ZONE))

# Which vendor answered for AI Overview in this run. Read by MODEL_VERSIONS,
# which takes no arguments and so cannot work it out for itself — and a stored
# run has to say which pipeline produced its numbers, or a Russian audit and a
# British one sit on one chart as though they were measured the same way.
AI_OVERVIEW_VENDOR = "dataforseo"

# The same account and the same credit pool, reading Bing instead of Google.
#
# Off by default, and deliberately so until a real run has been looked at. The
# vendor documents neither which countries Copilot draws a summary in nor
# whether it behaves outside English, and a model that silently returns nothing
# in Mexico would be reported as a brand absent from Copilot rather than as a
# Copilot that was never there. That is the distinction this codebase keeps
# having to defend, so the flag stays off until the answer is known.
COPILOT_ENABLED = (os.getenv("COPILOT_ENABLED", "false").lower() == "true"
                   and bool(DATAFORSEO_LOGIN) and bool(DATAFORSEO_PASSWORD))

# Google's conversational search, and a different product from the AI Overview
# block: its own endpoint, its own answers, its own citations.
#
# Scored with the assistants rather than apart from them, because it is asked
# the same thing they are. AI Mode takes a query of up to 700 characters and is
# built for questions put as sentences, which is exactly where Bing's summary
# drew nothing — so the prompt goes in unchanged, and the comparison with
# ChatGPT and the rest is a comparison of like with like.
AI_MODE_ENABLED = (os.getenv("AI_MODE_ENABLED", "false").lower() == "true"
                   and bool(DATAFORSEO_LOGIN) and bool(DATAFORSEO_PASSWORD))

# Yandex's generative answer — the one shown above the results on yandex.ru,
# and the single most-used AI surface in Russia by a wide margin.
#
# Reached through Yandex Cloud's Search API rather than by parsing a page.
# Every other route was a dead end: the organic Search API returns no
# generated text, DataForSEO removed Russia, Belarus and Yandex entirely, and
# the model Yandex published on Hugging Face is the base, not the one that
# answers in search. This endpoint is the vendor's own, and it returns the
# answer with the documents behind it.
#
# Slow. The published experience is answers taking up to two minutes, against
# the ninety seconds every other model here is given.
YANDEX_API_KEY = os.getenv("YANDEX_API_KEY", "")
YANDEX_FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "")
YANDEX_TIMEOUT = int(os.getenv("YANDEX_TIMEOUT", "200"))

# One generative request per second, which is Yandex's published quota, and
# the same shape of failure Perplexity had: the audit fires every prompt at
# once, one gets through, the rest come back 429. It did not look like a rate
# limit the first time either — the first live Russian run returned two 429s
# beside an unrelated crash, and only the failure tally kept both visible.
#
# Below the ceiling on purpose: the quota is per organisation, so a second
# audit running elsewhere is spending the same second. The hourly quota is
# 1,000 generative requests, which no audit of ours comes near.
YANDEX_QPS = float(os.getenv("YANDEX_QPS", "0.8"))
YANDEX_RETRIES = int(os.getenv("YANDEX_RETRIES", "4"))

_yandex_pace = asyncio.Lock()
_yandex_last = 0.0


async def _yandex_slot() -> None:
    """Wait until Yandex's window has room for one more request.

    The same spacing `_perplexity_slot` does, and deliberately a second copy
    rather than a shared helper: the two vendors publish different quotas and
    will change them on their own schedules, and one knob moved for the wrong
    vendor is a rate limit nobody can find.
    """
    global _yandex_last
    async with _yandex_pace:
        gap = 1.0 / YANDEX_QPS if YANDEX_QPS > 0 else 0.0
        wait = _yandex_last + gap - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _yandex_last = time.monotonic()
YANDEX_ENABLED = (os.getenv("YANDEX_ENABLED", "false").lower() == "true"
                  and bool(YANDEX_API_KEY) and bool(YANDEX_FOLDER_ID))

# Which Yandex a question is asked of. The endpoint takes a search domain, not
# a country, and the two only partly line up: everything outside the countries
# Yandex runs a domain for goes to yandex.com, which is a real answer about a
# real market rather than a silent substitution of a different one.
YANDEX_SEARCH_TYPES = {
    "RU": "SEARCH_TYPE_RU", "TR": "SEARCH_TYPE_TR", "KZ": "SEARCH_TYPE_KK",
    "BY": "SEARCH_TYPE_BE", "UZ": "SEARCH_TYPE_UZ",
}

# DataForSEO wants a place, not a country code.
#
# This table is the FALLBACK. The live list comes from DataForSEO itself (see
# `load_markets` below), because a hand-written one drifts and drifted: Japan
# and Ukraine were offered in the interface and missing here, so choosing them
# fell through to the United States and the report called the result Japan.
# Three copies of this list existed — two in the frontend, one here — and
# keeping them in step was somebody's job rather than a property of the code.
#
# What stays hand-written is only what the vendor cannot tell us: which markets
# to show first. The rest is whatever Google actually supports.
# Russia was in here, and should not have been: DataForSEO stopped selling it
# and Belarus, so the live list has neither. The fallback is only reached when
# the vendor cannot be read — and that is exactly when offering Russia does
# the most damage, because `dataforseo_market` would fall through to the
# United States and the report would call the result Russia. The same mistake
# this comment block was written about, surviving in the data below it.
#
# Russia and Belarus are real markets for the engines that reach them, and
# they are listed as such in EXTRA_MARKETS, which is a claim about the product
# rather than a claim about this vendor.
_FALLBACK_LOCATIONS = {
    "US": "United States", "GB": "United Kingdom", "UK": "United Kingdom",
    "TR": "Turkey", "DE": "Germany", "FR": "France",
    "ES": "Spain", "IT": "Italy", "NL": "Netherlands", "PL": "Poland",
    "AE": "United Arab Emirates", "KZ": "Kazakhstan", "CA": "Canada",
    "AU": "Australia", "IN": "India", "BR": "Brazil",
    # Spanish-speaking Americas. Absent until now, and absence here was not
    # neutral: an unlisted country fell through to the default, so an audit of
    # Chile asked DataForSEO for United States overviews and the report called
    # them Chile. Plausible numbers for the wrong market are worse than none.
    "CL": "Chile", "MX": "Mexico", "AR": "Argentina",
    "CO": "Colombia", "PE": "Peru",
    # Offered in the interface and absent here until now, which is how an audit
    # of Japan came back describing the United States.
    "JP": "Japan", "UA": "Ukraine",
}
# What `dataforseo_market` reads. Starts as the fallback and is replaced by the
# vendor's own list once that has been fetched, so a market resolves correctly
# even on the first request after a cold start.
DATAFORSEO_LOCATIONS = dict(_FALLBACK_LOCATIONS)
DATAFORSEO_DEFAULT_LOCATION = os.getenv("DATAFORSEO_LOCATION", "United States")

# The SERP endpoint requires a language; the keyword-volume endpoint must not be
# given one. Those are opposite rules on the same vendor, and treating them as
# one rule is how the language got dropped from the SERP call and broke it.
#
# Derived from the market rather than from the audit's interface language: a
# search in Germany is answered in German whichever language the dashboard is
# in, and the overview we are measuring is the one a German buyer sees.
# A default, not a constraint: the audit form lets the market and the language
# be chosen separately, because a brand selling into Spain may be courting
# English-speaking buyers there. This only decides which language is proposed
# when a market is picked. Unlisted countries get English, which is a guess and
# says so rather than pretending the list is complete.
DATAFORSEO_LANGUAGES = {
    "US": "en", "GB": "en", "UK": "en", "CA": "en", "AU": "en", "IN": "en",
    "IE": "en", "NZ": "en", "ZA": "en", "SG": "en", "PH": "en", "NG": "en",
    "RU": "ru", "KZ": "ru", "BY": "ru", "UA": "uk",
    "TR": "tr", "DE": "de", "AT": "de", "CH": "de",
    "FR": "fr", "BE": "fr", "ES": "es", "IT": "it", "NL": "nl", "PL": "pl",
    "PT": "pt", "BR": "pt", "AE": "en", "SA": "ar", "EG": "ar", "IL": "he",
    "CL": "es", "MX": "es", "AR": "es", "CO": "es", "PE": "es",
    "EC": "es", "UY": "es", "VE": "es", "CR": "es", "GT": "es",
    "JP": "ja", "KR": "ko", "CN": "zh-CN", "TW": "zh-TW", "HK": "zh-TW",
    "TH": "th", "VN": "vi", "ID": "id", "MY": "ms",
    "SE": "sv", "NO": "no", "DK": "da", "FI": "fi", "IS": "is",
    "CZ": "cs", "SK": "sk", "HU": "hu", "RO": "ro", "BG": "bg",
    "GR": "el", "HR": "hr", "RS": "sr", "SI": "sl", "LT": "lt",
    "LV": "lv", "EE": "et", "PK": "en", "BD": "bn", "LK": "en",
}
DATAFORSEO_DEFAULT_LANGUAGE = os.getenv("DATAFORSEO_LANGUAGE", "en")

# Which markets sit at the top of the list. The vendor returns its countries
# alphabetically, which puts Afghanistan first and the markets anyone actually
# audits three screens down.
MARKETS_PINNED = ["US", "GB", "DE", "FR", "ES", "IT", "NL", "PL",
                  "CA", "AU", "IN", "BR", "MX", "AE", "TR"]

# Markets our SERP vendor does not sell, which other engines can still answer
# about.
#
# DataForSEO dropped Russia and Belarus, and because the dropdown is built from
# its country list, those two markets disappeared from the product entirely —
# including for Yandex, which exists to answer exactly them, and for every
# model that runs its own search and never touches DataForSEO. One vendor's
# commercial decision had quietly become the boundary of what the whole product
# could measure.
#
# Listed here, they come back. What they cannot do is pretend to be whole: the
# three DataForSEO surfaces drop out of a run in these markets, by name and
# with a reason, which is the subject of MODEL_MARKETS below.
EXTRA_MARKETS = {"RU": "Russia", "BY": "Belarus"}

# One day. The list changes when a vendor gains or drops a country — rarely,
# but it does happen, and a cached copy from last week is the difference
# between a market quietly failing and a market quietly lying.
MARKETS_TTL = int(os.getenv("MARKETS_TTL", str(24 * 3600)))
MARKETS_CACHE_FILE = os.getenv("MARKETS_CACHE_FILE", "/tmp/nominor-markets.json")

_markets_loaded_at = 0.0
_markets_source = "fallback"
_markets_lock = asyncio.Lock()


def _apply_markets(by_code: dict[str, str], source: str) -> None:
    """Swap in a market table, keeping the aliases the rest of the code uses."""
    global DATAFORSEO_LOCATIONS, _markets_source
    merged = dict(by_code)
    if "GB" in merged:
        merged.setdefault("UK", merged["GB"])
    if source == "fallback":
        for code, name in _FALLBACK_LOCATIONS.items():
            merged.setdefault(code, name)
    # A live list REPLACES the built-in one rather than being added to it. The
    # built-in list is what we are trying to stop trusting: merging the two
    # would keep offering a market the vendor has dropped, which is the fault
    # being fixed, wearing a newer coat. Truncation is guarded by the size
    # check in the caller, not by holding on to stale names here.
    DATAFORSEO_LOCATIONS = merged
    _markets_source = source


async def load_markets(force: bool = False) -> dict[str, str]:
    """The countries Google SERP supports, from DataForSEO rather than memory.

    Lazy and cached. Not done at import: a cold start should not wait on a
    vendor, and an endpoint that cannot answer until a 30MB list arrives is a
    worse failure than a list that is a day old.

    The endpoint is free — DataForSEO bills nothing for its location
    dictionaries — so refreshing it costs time, not money.
    """
    global _markets_loaded_at
    if not force and time.time() - _markets_loaded_at < MARKETS_TTL:
        return DATAFORSEO_LOCATIONS

    async with _markets_lock:
        # Re-checked inside the lock: ten audits starting together should cost
        # one fetch, not ten.
        if not force and time.time() - _markets_loaded_at < MARKETS_TTL:
            return DATAFORSEO_LOCATIONS

        if not (DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD):
            _markets_loaded_at = time.time()
            return DATAFORSEO_LOCATIONS

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.get(
                    "https://api.dataforseo.com/v3/serp/google/locations",
                    auth=(DATAFORSEO_LOGIN, DATAFORSEO_PASSWORD),
                )
            if resp.status_code >= 400:
                raise RuntimeError(f"{resp.status_code}: {resp.text[:200]}")
            rows = (resp.json().get("tasks") or [{}])[0].get("result") or []
            by_code = {
                str(r["country_iso_code"]).upper(): r["location_name"]
                for r in rows
                if r.get("location_type") == "Country"
                and r.get("country_iso_code") and r.get("location_name")
            }
            if len(by_code) < 50:
                raise RuntimeError(f"only {len(by_code)} countries returned")
            _apply_markets(by_code, "dataforseo")
            _markets_loaded_at = time.time()
            try:
                with open(MARKETS_CACHE_FILE, "w") as fh:
                    json.dump(by_code, fh)
            except Exception as exc:
                print(f"markets cache write failed: {exc}")
            missing = sorted(set(_FALLBACK_LOCATIONS) - set(by_code) - {"UK"})
            print(f"markets: {len(by_code)} countries from DataForSEO"
                  + (f"; not offered by the vendor: {', '.join(missing)}" if missing else ""))
            return DATAFORSEO_LOCATIONS
        except Exception as exc:
            print(f"markets: live fetch failed ({exc})")

        try:
            with open(MARKETS_CACHE_FILE) as fh:
                cached = json.load(fh)
            if isinstance(cached, dict) and len(cached) >= 50:
                _apply_markets(cached, "cache")
                _markets_loaded_at = time.time()
                print(f"markets: {len(cached)} countries from the cached copy")
                return DATAFORSEO_LOCATIONS
        except FileNotFoundError:
            pass
        except Exception as exc:
            print(f"markets cache read failed: {exc}")

        # Retry in ten minutes rather than tomorrow: whatever we are serving
        # right now is not the list we want to be serving.
        _markets_loaded_at = time.time() - MARKETS_TTL + 600
        # Says which of the two actually happened. An earlier version printed
        # "falling back to the built-in markets" on both paths, including the
        # one where a perfectly good list from this morning was still loaded
        # and still being used — a log line describing a different program.
        if _markets_source == "fallback":
            print(f"markets: no vendor and no cached copy; using the "
                  f"{len(_FALLBACK_LOCATIONS)} built-in markets")
        else:
            print(f"markets: refresh failed; keeping the "
                  f"{len(DATAFORSEO_LOCATIONS)} markets already loaded "
                  f"from the {_markets_source}")
        return DATAFORSEO_LOCATIONS


def market_names() -> dict[str, str]:
    """Every market the product can be asked about, whoever answers it.

    Deliberately NOT merged into DATAFORSEO_LOCATIONS, which is the lookup for
    what to send that vendor. A Russia in there would be posted to DataForSEO
    as a location it does not sell, and `dataforseo_market` would fall back to
    the United States — US overviews filed under the name of the market that
    was asked for, which is the exact failure that function exists to prevent.
    """
    names = dict(DATAFORSEO_LOCATIONS)
    for code, name in EXTRA_MARKETS.items():
        names.setdefault(code, name)
    return names


def markets_payload() -> dict:
    """What the interface builds its dropdown from.

    Each market carries the models that cannot answer it. Empty for almost all
    of them, and the interface can say so before a run rather than leaving
    someone to notice afterwards that three columns are missing.
    """
    names = market_names()
    order = {code: i for i, code in enumerate(MARKETS_PINNED)}
    codes = [c for c in names if c != "UK"]
    codes.sort(key=lambda c: (order.get(c, len(order)), names[c]))
    return {
        "source": _markets_source,
        "pinned": [c for c in MARKETS_PINNED if c in names],
        "markets": [
            {"code": c,
             "name": names[c],
             "language": DATAFORSEO_LANGUAGES.get(c, DATAFORSEO_DEFAULT_LANGUAGE),
             # Only when there is something to say. A key present on every
             # market and empty on 211 of them is noise the client has to
             # filter; present only where it matters, it is a fact.
             **({"unavailable": off} if (off := models_off_market(c)) else {})}
            for c in codes
        ],
    }

_MARKETS_WARNED: set[str] = set()


def dataforseo_market(country: str) -> tuple[str, str]:
    """The place and language to ask for — and a complaint when we had to guess.

    Three call sites used to spell this inline as `.get(code, DEFAULT)`, which
    turned an unlisted country silently into the United States. Silently is the
    whole problem: the audit then reports US overviews under the name of the
    market that was requested, and nothing anywhere contradicts it.

    It still falls back, because refusing to run is not better than running in
    the default market. But it says so, once per unknown code, so the gap shows
    up in a log rather than in a customer's report.
    """
    code = (country or "").strip().upper()
    location = DATAFORSEO_LOCATIONS.get(code)
    if location is None:
        if code and code not in _MARKETS_WARNED:
            _MARKETS_WARNED.add(code)
            print(f"WARNING: no DataForSEO market for country {code!r}; using "
                  f"{DATAFORSEO_DEFAULT_LOCATION}. Overviews will describe that "
                  f"market, not {code!r}.")
        location = DATAFORSEO_DEFAULT_LOCATION
    return location, DATAFORSEO_LANGUAGES.get(code, DATAFORSEO_DEFAULT_LANGUAGE)

# How often the phrase is searched on Google. Billed per request rather than per
# keyword, so the whole prompt set costs one call — about nine cents — and the
# figure is a monthly average that barely moves, so it does not need refreshing
# every audit.
#
# This is Google search volume, not prompt volume. Nobody sells prompt volume:
# the model vendors do not publish it. It is a proxy for which prompts matter,
# and the screen has to say which of the two it is showing.
KEYWORD_VOLUME_ENABLED = (os.getenv("KEYWORD_VOLUME_ENABLED", "false").lower() == "true"
                          and bool(DATAFORSEO_LOGIN) and bool(DATAFORSEO_PASSWORD))

# Hard limits from the API, not guesses: a keyword over either is rejected
# rather than returned empty. Most conversational prompts fail the word count,
# which is the real ceiling on how much of a set this can cover without an
# agent rewriting the prompts into search phrases first.
KEYWORD_MAX_WORDS = 10
KEYWORD_MAX_CHARS = 80

# Newest path first, legacy second: DataForSEO says to migrate off the old one,
# and an account may be on either.
# Once DataForSEO rejects or suspends the credentials, stop calling it.
#
# ask_ai_overview runs per prompt, so an audit of twenty prompts with a wrong
# password fired twenty parallel rejected requests from a datacentre IP against
# a days-old account. That is indistinguishable from credential stuffing, and
# their risk system suspended the account for it — a self-inflicted outage
# caused by retrying rather than by the wrong password itself.
#
# Any auth-shaped failure latches, and the rest of the audit skips the call
# entirely.
#
# It used to clear only on restart, on the reasoning that a redeploy follows
# fixing the credentials anyway. That holds for a wrong password and fails for
# the commoner case: the account runs out of money, somebody tops it up, and
# nothing works until an unrelated deploy happens to restart the process. So
# the latch expires on its own — long enough to stop a fan-out hammering a
# refusing vendor, short enough that paying the bill is the only fix needed.
_DATAFORSEO_LOCKED = ""
_DATAFORSEO_LOCKED_AT = 0.0
DATAFORSEO_LOCK_SECONDS = int(os.getenv("DATAFORSEO_LOCK_SECONDS", "600"))


def _lock_dataforseo(reason: str) -> None:
    global _DATAFORSEO_LOCKED, _DATAFORSEO_LOCKED_AT
    _DATAFORSEO_LOCKED = reason
    _DATAFORSEO_LOCKED_AT = time.time()


def dataforseo_locked() -> str:
    """The reason calls are being skipped, or "" once the latch has expired."""
    global _DATAFORSEO_LOCKED, _DATAFORSEO_LOCKED_AT
    if not _DATAFORSEO_LOCKED:
        return ""
    if time.time() - _DATAFORSEO_LOCKED_AT >= DATAFORSEO_LOCK_SECONDS:
        print(f"DataForSEO latch expired after {DATAFORSEO_LOCK_SECONDS}s, trying again")
        _DATAFORSEO_LOCKED, _DATAFORSEO_LOCKED_AT = "", 0.0
        return ""
    return _DATAFORSEO_LOCKED


def dataforseo_reason(resp) -> str:
    """Why DataForSEO refused, in the words that actually say why.

    The vendor answers an HTTP error with its ordinary envelope, and that
    envelope opens with about 150 characters of version string, a 20000 "Ok."
    for the request itself, timing and cost before it reaches `tasks`. So
    `resp.text[:200]` returns the part that says nothing and stops a character
    or two short of the part that does.

    On the 402 that prompted this, the message on screen read `"status_code":
    20000, "status_message": "Ok."` while the real answer — 40200, Payment
    Required — sat just past the cut. Reading the task is the whole fix.
    """
    body = (resp.text or "").strip()
    try:
        data = resp.json()
    except Exception:
        return f"{resp.status_code}: {body[:200]}" if body else f"HTTP {resp.status_code}"
    if not isinstance(data, dict):
        return f"{resp.status_code}: {body[:200]}"

    tasks = data.get("tasks") or []
    task = tasks[0] if tasks and isinstance(tasks[0], dict) else {}
    code = task.get("status_code")
    message = (task.get("status_message") or "").strip()
    try:
        failed = int(code) >= 40000
    except (TypeError, ValueError):
        failed = False
    if failed:
        return f"{resp.status_code}: {code} {message}".rstrip()

    # No per-task failure to read, so the envelope's own words are the best
    # there is — still prefixed with the HTTP status, which is the one thing
    # that is certainly true.
    top = (data.get("status_message") or "").strip()
    return f"{resp.status_code}: {top}" if top else f"{resp.status_code}: {body[:200]}"

# The latch alone does not help against a full fan-out: twenty prompts all start
# before the first one fails, so all twenty requests go out anyway — measured,
# not assumed. Limiting how many are in flight is what gives the latch something
# to catch. It also suits what this is: a paid, rate-limited, fraud-monitored
# SERP vendor rather than a model API built for parallel load.
DATAFORSEO_CONCURRENCY = int(os.getenv("DATAFORSEO_CONCURRENCY", "3"))
_dataforseo_gate = asyncio.Semaphore(DATAFORSEO_CONCURRENCY)

# Auth and account-state failures, as opposed to "this query had no overview".
# 40100 unauthorized, 40200 payment required, 40201 account suspended.
#
# 40101 is deliberately NOT here, and the comment above is why it ever was: it
# sits between two codes that are about the account, so it was swept in with
# them by its number rather than its meaning. It means the search engine
# errored on one query, after DataForSEO had already retried internally —
# nothing to do with the account, and they refund it.
#
# Treating it as fatal cost far more than the query it belonged to. One flaky
# fetch tripped the latch, and the latch is account-wide: every remaining
# prompt in the audit got nothing, and so did the next ten minutes. AI
# Overviews would pass a single test and then vanish from a real run, which is
# exactly how it presented.
DATAFORSEO_FATAL = {40100, 40200, 40201, 40202}

KEYWORD_VOLUME_PATHS = [
    "/v3/keywords_data/google_ads/search_volume/live",
    "/v3/keywords_data/google/search_volume/live",
]

# Google Ads keeps its own list of places, separate from the one the SERP
# endpoints use, and the names in it do not all match. Sending `location_name:
# "Russia"` to the volume endpoint returns `40501 Invalid Field:
# 'location_name'` while the identical string works for SERP — which is what it
# did in production, silently emptying the volume column.
#
# The numeric code has no such problem. For a country it is Google's geo target
# criteria ID, which is 2000 + the ISO 3166-1 numeric code: the United States is
# 840 and 2840, Russia is 643 and 2643.
#
# Kept to the markets DATAFORSEO_LOCATIONS already offers, so the two maps
# cannot disagree about which places exist.
# Russia removed with the same entry in _FALLBACK_LOCATIONS and for the same
# reason: a code here for a country the vendor does not sell is an invitation
# to send it one.
DATAFORSEO_LOCATION_CODES = {
    "US": 2840, "GB": 2826, "UK": 2826, "CA": 2124, "AU": 2036, "IN": 2356,
    "KZ": 2398, "TR": 2792, "DE": 2276, "FR": 2250, "ES": 2724,
    "IT": 2380, "NL": 2528, "PL": 2616, "BR": 2076, "AE": 2784,
    # Google's geo target IDs are 2000 plus the ISO 3166-1 numeric code, which
    # is how every line above checks out and how these were derived.
    "CL": 2152, "MX": 2484, "AR": 2032, "CO": 2170, "PE": 2604,
}

# The registry. Every model the audit knows about is declared here once, in
# display order, with the switch that says whether it can run at all.
#
# Adding a model means two edits: a line here and an ask_* function registered
# in ASK. Availability, per-audit selection, how the prompt is put, scoring,
# competitor counts and status all read from the registry, so a new model
# cannot be added and then quietly left out of the numbers.
MODEL_SWITCHES: dict[str, "callable[[], bool]"] = {
    "chatgpt": lambda: True,                 # no switch: without it there is no audit
    "gemini": lambda: GEMINI_ENABLED,
    "perplexity": lambda: PERPLEXITY_ENABLED,
    "claude": lambda: CLAUDE_ENABLED,
    "deepseek": lambda: DEEPSEEK_ENABLED,
    "ai_overview": lambda: AI_OVERVIEW_ENABLED,
    "copilot": lambda: COPILOT_ENABLED,
    "ai_mode": lambda: AI_MODE_ENABLED,
    "yandex": lambda: YANDEX_ENABLED,
}
ALL_MODELS = list(MODEL_SWITCHES)

# Which markets each model can answer about.
#
# Not every engine reaches every country, and the three that go through
# DataForSEO reach exactly the countries DataForSEO sells. Before this, the
# product had no way to express that: a market was either in the dropdown or
# it was not, so one vendor dropping Russia removed Russia from every model,
# including the ones that never touch that vendor.
#
# A model that cannot answer a market is dropped from the run and named, with
# the reason, in `model_status`. It is not asked and silently given nothing:
# "we do not measure this engine here" and "this engine did not name you" are
# opposite findings, and the second one is the one a reader assumes when a
# column is empty.
MODEL_MARKETS: dict[str, "callable[[str], bool]"] = {
    "chatgpt": lambda c: True,
    "gemini": lambda c: True,
    "perplexity": lambda c: True,
    "claude": lambda c: True,
    "deepseek": lambda c: True,
    # The vendor's own country list, not ours. `DATAFORSEO_LOCATIONS` is
    # refreshed from DataForSEO daily, so a country it gains or drops changes
    # this answer without anyone editing a list here — which is the point:
    # the last hardcoded copy of this knowledge is what went stale.
    # Either vendor will do. Bright Data covers what DataForSEO does not, so
    # with it switched on there is no market Google cannot be asked about —
    # and with it off, the boundary is where it was.
    "ai_overview": lambda c: c in DATAFORSEO_LOCATIONS or BRIGHTDATA_ENABLED,
    "copilot": lambda c: c in DATAFORSEO_LOCATIONS,
    "ai_mode": lambda c: c in DATAFORSEO_LOCATIONS,
    # Yandex runs search domains for a handful of countries and answers
    # everywhere else from yandex.com. That is a real answer about a real
    # market rather than a substitution, so there is nothing to exclude.
    "yandex": lambda c: True,
}


def serves_market(model: str, country: str) -> bool:
    """Can this model answer about this market at all?

    Unknown models are allowed through. A model missing from the table is a
    bug in the table, and refusing to run it would turn that bug into a silent
    zero — the assertion below is what catches it instead, at import.
    """
    test = MODEL_MARKETS.get(model)
    return True if test is None else bool(test((country or "").strip().upper()))


def models_off_market(country: str) -> list[str]:
    """The models that cannot answer this market, in registry order."""
    return [m for m in ALL_MODELS if not serves_market(m, country)]

# Measured, but never averaged into the headline score.
#
# Copilot's summary is a search feature, and it answers search phrases. Asked
# the conversational prompts the chat models get, Bing drew no summary at all —
# ten queries in ten, three runs running, confirmed by hand on bing.com. So
# Copilot is asked the short phrase the prompt is about instead.
#
# Which means it is answering a different question from the rest, and a score
# is only meaningful over one question. Averaged in, it would quietly turn the
# headline into a blend of "what assistants say when asked a sentence" and
# "what Bing summarises when typed a phrase" — two different things behind one
# number, which is the fault this codebase exists to avoid. It gets its own
# figure, beside the others, saying what it measured.
SEPARATE_SCORE = {"copilot"}

# The phrase a model should be asked, which is the prompt for everything but
# Copilot. Falls back to the prompt when no phrase could be derived — rarely
# useful against Bing, but it is a real measurement of a real query, and the
# row records which one was asked.
def query_for(model: str, prompt: str, phrases: dict[str, str]) -> str:
    if model in SEPARATE_SCORE:
        return phrases.get(prompt) or prompt
    return prompt

# The exact model string each one answers with, read at request time rather than
# at import: these are env vars, and a run has to record what actually answered.
MODEL_VERSIONS: dict[str, "callable[[], str]"] = {
    "chatgpt": lambda: OPENAI_SEARCH_MODEL,
    # The backend is part of what answered, not a deployment detail: the same
    # model name served through Vertex and through the Gemini API is two
    # different bills and, with the location config, potentially two different
    # answers. A stored run should say which one it was.
    "gemini": lambda: f"{GEMINI_MODEL} via vertex" if GEMINI_VERTEX else GEMINI_MODEL,
    "perplexity": lambda: PERPLEXITY_MODEL,
    # The search tool version belongs here too. It decides what Claude was able
    # to do while answering, so two runs on the same model with different tool
    # versions are not the same measurement.
    "claude": lambda: f"{CLAUDE_MODEL} + {CLAUDE_SEARCH_TOOL}",
    "deepseek": lambda: DEEPSEEK_MODEL,
    "ai_overview": lambda: f"google ai overview via {AI_OVERVIEW_VENDOR}",
    # Named for the surface, not the brand: this is the summary on a Bing
    # results page, not the Copilot app, and a stored run should not let the
    # two be confused later.
    "copilot": lambda: "bing copilot summary via dataforseo",
    "ai_mode": lambda: "google ai mode via dataforseo",
    "yandex": lambda: "yandex generative search via yandex cloud",
}

# How to ask each model. Filled in below as the ask_* functions are defined;
# run_prompt reads this rather than naming models one by one, so a model added
# to the registry is actually put to the question.
ASK: dict[str, "callable"] = {}


def available_models() -> list[str]:
    """Models that could run right now, before the client narrows them."""
    return [m for m, on in MODEL_SWITCHES.items() if on()]


def selected_models(requested: list[str] | None, country: str = "") -> list[str]:
    """What this audit will actually run.

    A requested model that is switched off globally stays off: the request
    narrows, it never enables. An empty intersection falls back to everything
    available, because measuring nothing and reporting 0% would read as "you are
    invisible" when the truth is "you measured nothing".

    The market filter is applied last and is not subject to that fallback. If
    nothing can answer this market, the honest answer is nothing: falling back
    to "everything available" would run models that cannot reach the country
    and report their silence as the brand's absence from it.
    """
    avail = available_models()
    if requested:
        want = {m.strip().lower() for m in requested if m and m.strip()}
        avail = [m for m in avail if m in want] or avail

    code = (country or "").strip().upper()
    if not code:
        return avail
    keep = [m for m in avail if serves_market(m, code)]
    for m in avail:
        if m not in keep:
            MODEL_OFF_MARKET[m] = f"not measured in this market ({code})"
    return keep

def _collect_gemini_urls(response) -> list[str]:
    """Grounding citations, read defensively: the shape of this metadata has moved
    between SDK versions, and a missing attribute must cost us the sources, not the
    whole answer."""
    urls: list[str] = []
    try:
        for cand in (getattr(response, "candidates", None) or []):
            meta = getattr(cand, "grounding_metadata", None)
            for chunk in (getattr(meta, "grounding_chunks", None) or []):
                uri = getattr(getattr(chunk, "web", None), "uri", None)
                if uri:
                    urls.append(uri)
    except Exception as e:
        print(f"Gemini grounding metadata unreadable: {e}")
    return list(dict.fromkeys(urls))


# Where a market is, for the one model that localises by coordinates.
#
# Every other model takes a country: OpenAI a user_location, DataForSEO a place
# name. Gemini takes a point on the globe, in toolConfig.retrievalConfig —
# which sits beside the search tool rather than inside it, and is why ask_gemini
# went without a country for as long as it did. The tool's own config is empty,
# so reading only that gives the firm impression there is nothing to set.
#
# These are each country's commercial centre rather than its geographic middle,
# because a coordinate is being asked to stand in for "what a buyer here is
# shown", and that is the closest a point gets to it. It is still a weaker
# claim than the other three make, and the dashboard should not pretend
# otherwise: they are given a market, this one is given a place in it.
COUNTRY_LATLNG = {
    "US": (40.7128, -74.0060),    # New York
    "GB": (51.5074, -0.1278),     # London
    "CA": (43.6532, -79.3832),    # Toronto
    "AU": (-33.8688, 151.2093),   # Sydney
    "IN": (19.0760, 72.8777),     # Mumbai
    "RU": (55.7558, 37.6173),     # Moscow
    "KZ": (43.2220, 76.8512),     # Almaty
    "TR": (41.0082, 28.9784),     # Istanbul
    "DE": (52.5200, 13.4050),     # Berlin
    "FR": (48.8566, 2.3522),      # Paris
    "ES": (40.4168, -3.7038),     # Madrid
    "IT": (41.9028, 12.4964),     # Rome
    "NL": (52.3676, 4.9041),      # Amsterdam
    "PL": (52.2297, 21.0122),     # Warsaw
    "BR": (-23.5505, -46.6333),   # São Paulo
    "AE": (25.2048, 55.2708),     # Dubai
    "CL": (-33.4489, -70.6693),   # Santiago
    "MX": (19.4326, -99.1332),    # Mexico City
    "AR": (-34.6037, -58.3816),   # Buenos Aires
}

# Latched off once the backend refuses the field, so a parameter that one
# backend does not accept costs one prompt rather than every prompt. The
# alternative — retrying each time — doubles the bill for the whole audit to
# re-learn the same no.
_gemini_retrieval_ok = True


def _country_code(country: str) -> str:
    """ISO-style code, with the one alias the rest of the file already carries.

    "UK" appears throughout because DataForSEO is given it, but it is not a
    region subtag: "en-UK" is not a language code and "en-GB" is.
    """
    code = (country or "").strip().upper()
    return "GB" if code == "UK" else code


def _gemini_retrieval(country: str):
    """The market, in the two forms Gemini accepts, or None when neither is known.

    The language comes from DATAFORSEO_LANGUAGES rather than a second table of
    its own: it already answers "what language is a search in this market
    answered in", which is the same question, and two tables would drift.
    """
    code = _country_code(country)
    point = COUNTRY_LATLNG.get(code)
    lang = DATAFORSEO_LANGUAGES.get(code)
    if not point and not lang:
        return None
    return genai_types.RetrievalConfig(
        lat_lng=(genai_types.LatLng(latitude=point[0], longitude=point[1])
                 if point else None),
        language_code=(f"{lang}-{code}" if lang and code else lang),
    )


async def ask_gemini(prompt: str, country: str = "") -> str:
    global _gemini_retrieval_ok
    if not GEMINI_ENABLED:
        MODEL_ERRORS["gemini"] = "disabled"
        return ""

    retrieval = _gemini_retrieval(country) if _gemini_retrieval_ok else None
    for attempt in ("located", "plain"):
        config: dict = {"tools": [{"google_search": {}}]}
        if retrieval is not None and attempt == "located":
            config["tool_config"] = genai_types.ToolConfig(retrieval_config=retrieval)
        try:
            response = gemini_client().models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config,
            )
            text = response.text or ""
            # Same shape as the OpenAI path, so link extraction and the Sources list on
            # screen do not have to know which model answered.
            urls = _collect_gemini_urls(response)
            if urls:
                text += "\n\nSources: " + " ".join(urls)
            where = " (located)" if config.get("tool_config") else ""
            print(f"Gemini OK{where}: {len(text)} chars, {len(urls)} cited urls")
            MODEL_ERRORS.pop("gemini", None)
            return text
        except Exception as e:
            # A backend that will not take the location should cost the location,
            # not the model. Drop it, say so once, and ask the question again
            # plainly — an unlocalised answer is worth more than no answer, as
            # long as nobody is told it was localised.
            if attempt == "located" and retrieval is not None:
                print(f"Gemini refused the location, retrying without it: {e}")
                _gemini_retrieval_ok = False
                retrieval = None
                continue
            print(f"Gemini error: {e}")
            MODEL_ERRORS["gemini"] = str(e)[:300]
            return ""
    return ""

"""Perplexity moved Sonar off /chat/completions onto the Agent API, and the two
descriptions of where it went disagree: the live API's own 403 says
`/v1/responses`, while the migration guide's curl example posts to `/v1/agent`
with a `preset` instead of a `model`. Both may be true — one OpenAI-compatible,
one native — and neither can be confirmed from here without a key.

So the shapes are a list, tried in order until one answers, and the one that
worked is remembered for the rest of the process. The server's own error message
is first because it is the more direct evidence. If Perplexity changes this
again, the fix is a line in this list rather than a rewrite.
"""

PERPLEXITY_PRESET = os.getenv("PERPLEXITY_PRESET", "fast")

# Perplexity's Agent API is rate limited to one request per second on tier 0,
# counted across the whole organisation rather than per key.
#
# An audit fires every prompt at every model at once. Against a one-second
# window that means exactly one prompt gets through and the rest come back 429,
# which is precisely what two consecutive runs showed: Perplexity answered one
# prompt in ten, twice, while the credits were paid and the endpoint was right.
# It did not look like a rate limit because nothing retried and the single
# success erased the error.
#
# Below the ceiling on purpose: the limit is organisation-wide, so a second
# audit running elsewhere is spending the same second.
PERPLEXITY_QPS = float(os.getenv("PERPLEXITY_QPS", "0.8"))
PERPLEXITY_RETRIES = int(os.getenv("PERPLEXITY_RETRIES", "4"))

_perplexity_pace = asyncio.Lock()
_perplexity_last = 0.0


async def _perplexity_slot() -> None:
    """Wait until the vendor's window has room for one more request.

    A semaphore would cap how many run at once, which is not the limit being
    enforced: one request per second is about how often a request may START,
    whatever is still in flight. So this spaces departures instead, and holds
    the lock while it waits so ten callers queue rather than all reading the
    same timestamp and leaving together.
    """
    global _perplexity_last
    async with _perplexity_pace:
        gap = 1.0 / PERPLEXITY_QPS if PERPLEXITY_QPS > 0 else 0.0
        wait = _perplexity_last + gap - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _perplexity_last = time.monotonic()


def _retry_after(resp) -> float:
    try:
        return max(0.0, float(resp.headers.get("Retry-After", "")))
    except (TypeError, ValueError):
        return 0.0

PERPLEXITY_SHAPES: list[tuple[str, str]] = [
    # (path, how the body names the thing to run)
    ("/v1/responses", "model"),   # what the live 403 pointed at
    ("/v1/agent", "preset"),      # what the migration guide shows
    ("/chat/completions", "chat"),  # the old one, for a key still on it
]
_perplexity_shape: int | None = None   # index of the one that answered


def _perplexity_model(kind: str) -> str:
    """The configured model, spelled the way this shape spells it.

    The Agent API namespaces its models — `perplexity/sonar`, never the bare
    `sonar` — while the retired chat endpoint wants the bare one. Rather than
    make the env var pick a side and break the other, each shape rewrites the
    configured name for itself, so PERPLEXITY_MODEL=sonar stays correct wherever
    it lands.
    """
    name = (PERPLEXITY_MODEL or "sonar").strip()
    if kind == "chat":
        return name.split("/")[-1]
    return name if "/" in name else f"perplexity/{name}"


def _perplexity_body(kind: str, prompt: str) -> dict:
    if kind == "chat":
        return {"model": _perplexity_model(kind),
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": MAX_ANSWER_TOKENS}
    if kind == "preset":
        # A preset carries its own search behaviour, so no tool is added here.
        return {"preset": PERPLEXITY_PRESET, "input": prompt}
    # Search has to be asked for now. The old code leaned on Perplexity always
    # searching, which was true of Sonar and is not true of the Agent API: a
    # request without the tool is answered from the model's memory. That would
    # not look like a failure — a fluent answer still arrives — it would quietly
    # measure what the model remembers instead of what it tells someone asking
    # today. Same swap the DeepSeek note warns about, minus the warning.
    return {"model": _perplexity_model(kind),
            "input": prompt,
            "tools": [{"type": "web_search"}],
            "max_output_tokens": MAX_ANSWER_TOKENS}


def _perplexity_text(data: dict) -> str:
    """The answer, wherever this version of the API puts it."""
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    # The typed trace: find the message item and join its text parts.
    parts: list[str] = []
    for item in (data.get("output") or []):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for c in (item.get("content") or []):
            if isinstance(c, dict) and isinstance(c.get("text"), str):
                parts.append(c["text"])
    if parts:
        return "\n".join(parts)
    # The old chat shape.
    return ((data.get("choices") or [{}])[0].get("message", {}) or {}).get("content", "") or ""


def _perplexity_urls(data: dict) -> list[str]:
    """Every source, from whichever place this version lists them.

    The migration guide describes the results list but not the name of the field
    holding the URL, so a result contributes its `url` if it has one and
    otherwise the first value in it that looks like a link. Guessing the key
    would mean silently losing the sources the moment it is not `url`.
    """
    urls: list[str] = []

    def take(results) -> None:
        for item in (results or []):
            if isinstance(item, str) and item.startswith("http"):
                urls.append(item)
            elif isinstance(item, dict):
                u = item.get("url")
                if not (isinstance(u, str) and u.startswith("http")):
                    u = next((v for v in item.values()
                              if isinstance(v, str) and v.startswith("http")), None)
                if u:
                    urls.append(u)

    for item in (data.get("output") or []):
        if isinstance(item, dict) and item.get("type") == "search_results":
            take(item.get("results"))
    take(data.get("search_results"))
    take(data.get("citations"))
    return list(dict.fromkeys(urls))


async def ask_perplexity(prompt: str, country: str = "") -> str:
    """Perplexity always searches, so there is no tool to switch on.

    The sources come back as structured fields rather than inside the prose, so
    they are folded into the same "Sources:" block the other models produce.
    Without that the answer would reach the screen with no sources at all —
    Perplexity cites with bare [1] markers and rarely inlines a URL.

    `country` is accepted and not sent. The Agent API does take search filters,
    under tools[web_search].filters, but the migration guide does not spell the
    key for a market — and the guide is explicit that an unmapped field returns
    400, which would take Perplexity out of every audit rather than one. It goes
    in once a real response has shown the name, not before.
    """
    global _perplexity_shape
    if not PERPLEXITY_ENABLED:
        MODEL_ERRORS["perplexity"] = "disabled"
        return ""

    order = list(range(len(PERPLEXITY_SHAPES)))
    if _perplexity_shape is not None:
        order.remove(_perplexity_shape)
        order.insert(0, _perplexity_shape)

    tried: list[str] = []
    for i in order:
        path, kind = PERPLEXITY_SHAPES[i]
        try:
            for attempt in range(PERPLEXITY_RETRIES + 1):
                await _perplexity_slot()
                async with httpx.AsyncClient(timeout=90) as client:
                    resp = await client.post(
                        f"https://api.perplexity.ai{path}",
                        headers={"Authorization": f"Bearer {PERPLEXITY_API_KEY}",
                                 "Content-Type": "application/json"},
                        json=_perplexity_body(kind, prompt),
                    )
                if resp.status_code != 429:
                    break
                # The pacing above should keep us under the window, but the
                # limit is organisation-wide and this process is not the only
                # thing that can spend it. Waiting is the whole fix: a 429 is
                # the one failure where trying the same request again later is
                # certain to be the right move, and dropping it loses a prompt
                # we have already decided to pay for.
                if attempt == PERPLEXITY_RETRIES:
                    break
                await asyncio.sleep(_retry_after(resp) or min(2 ** attempt, 8))
            if resp.status_code >= 400:
                note = f"{resp.status_code} on {path}: {resp.text[:200]}"
                tried.append(note)
                print(f"Perplexity {note}")
                # 401 is the key, not the shape, and no other path will fix it —
                # stop rather than turn one clear failure into three. 403 is not
                # treated that way: the migration notice arrives as a 403.
                if resp.status_code == 401:
                    note_failure("perplexity", "bad key (401)")
                    break
                # Nor is a 429 about the shape. Walking the other two paths
                # during a rate limit spends the next two windows proving the
                # same thing, and takes the windows from prompts that could
                # have used them.
                if resp.status_code == 429:
                    note_failure("perplexity", "rate limited (429)")
                    break
                note_failure("perplexity", f"HTTP {resp.status_code}")
                continue

            data = resp.json()

            # A failed run arrives inside a 200: `status` says so and the body
            # carries the error. Judging by the HTTP code alone files that under
            # "answered with no text", which names the symptom and loses the
            # cause — the thing we are here to stop doing.
            state = data.get("status")
            if state in ("failed", "cancelled"):
                note = f"{path} returned status={state}: {str(data.get('error'))[:200]}"
                tried.append(note)
                print(f"Perplexity {note}")
                note_failure("perplexity", f"status={state}")
                continue

            text = _perplexity_text(data)
            if not text:
                note = f"{path} answered with no text: {str(data)[:200]}"
                tried.append(note)
                print(f"Perplexity {note}")
                note_failure("perplexity", "answered with no text")
                continue

            urls = _perplexity_urls(data)
            if urls:
                text += "\n\nSources: " + " ".join(urls)
            if _perplexity_shape != i:
                print(f"Perplexity: using {path} ({kind})")
            _perplexity_shape = i
            print(f"Perplexity OK: {len(text)} chars, {len(urls)} cited urls")
            MODEL_ERRORS.pop("perplexity", None)
            return text
        except Exception as e:
            note = f"{path}: {str(e)[:200]}"
            tried.append(note)
            print(f"Perplexity error on {note}")
            note_failure("perplexity", type(e).__name__)
            continue

    # Every shape's failure, not only the last one attempted. The old line
    # overwrote on each pass, so the migration notice from the retired endpoint
    # buried whatever the current endpoint had actually said — the reason was
    # collected and then discarded one line before it was needed.
    MODEL_ERRORS["perplexity"] = " | ".join(tried) if tried else "no response"
    return ""


def _deepseek_searched(data: dict) -> bool:
    """Did a search actually run behind this answer?

    Two places say so and either will do, because the vendor documents both
    and this code has just been caught trusting one undocumented assumption
    too many. `usage.server_tool_use` counts the tool calls; the output array
    carries a `web_search_call` item per call.

    The question matters because `tool_choice` cannot force this tool — the
    model decides. An answer it chose not to search for is the model's memory
    of a brand, which is a real fact about the model and a different one from
    what this audit measures, and the two are indistinguishable in the prose.
    """
    usage = (data.get("usage") or {}).get("server_tool_use")
    if isinstance(usage, dict) and any(
            isinstance(v, int) and v > 0 for v in usage.values()):
        return True
    if isinstance(usage, int) and usage > 0:
        return True
    for item in (data.get("output") or []):
        if isinstance(item, dict) and item.get("type") == "web_search_call":
            return True
    return False


async def ask_deepseek(prompt: str, country: str = "") -> str:
    """DeepSeek, with the search it runs on its own servers.

    The Responses endpoint plus a web_search tool; no second vendor. There is
    deliberately no fallback to /chat/completions — that endpoint answers from
    memory, and an answer from memory is a different measurement wearing the
    same label. Better a model that reports a failure than one that quietly
    starts measuring what it remembers.
    """
    if not DEEPSEEK_ENABLED:
        MODEL_ERRORS["deepseek"] = "disabled"
        return ""
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            resp = await client.post(
                "https://api.deepseek.com/responses",
                headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                         "Content-Type": "application/json"},
                json={"model": DEEPSEEK_MODEL,
                      # `deepseek_web_search`, not `web_search`. Their name for
                      # it, and the whole point of this call: with the wrong
                      # type the tool is never attached, and the model answers
                      # from memory with no sign on the response that it did.
                      "tools": [{"type": "deepseek_web_search"}],
                      "input": prompt},
            )
        if resp.status_code >= 400:
            detail = f"{resp.status_code}: {resp.text[:200]}"
            print(f"DeepSeek error {detail}")
            MODEL_ERRORS["deepseek"] = detail
            return ""
        data = resp.json()
        # Same family of shapes as the Perplexity Agent API, so the same readers
        # work and there is one place to fix if either moves again.
        text = _perplexity_text(data)
        if not text:
            MODEL_ERRORS["deepseek"] = f"answered with no text: {str(data)[:200]}"
            return ""
        if not _deepseek_searched(data):
            # The docstring above promises this endpoint measures what the
            # model tells someone asking today, not what it remembers. Nothing
            # was checking. An answer with no search behind it is the other
            # quantity, and it arrives looking exactly like a good one — which
            # is how a wrong tool name survived in this function unnoticed
            # until someone read the vendor's guide.
            detail = "answered without searching - measuring memory, not retrieval"
            print(f"DeepSeek {detail}")
            MODEL_ERRORS["deepseek"] = detail
            note_failure("deepseek", "no search performed")
            return ""
        urls = _perplexity_urls(data)
        if urls:
            text += "\n\nSources: " + " ".join(urls)
        print(f"DeepSeek OK: {len(text)} chars, {len(urls)} cited urls")
        MODEL_ERRORS.pop("deepseek", None)
        return text
    except Exception as e:
        print(f"DeepSeek error: {e}")
        MODEL_ERRORS["deepseek"] = str(e)[:300]
        return ""


def _claude_reply(data: dict) -> tuple[str, list[str], list[str]]:
    """The answer, the pages it cited, and the pages the search merely found.

    Three lists rather than two because the API reports two different facts and
    the difference is the one this product exists to keep. A
    `web_search_tool_result` block is what the search engine handed back; a
    citation on a text block is what Claude used in the sentence it wrote.

    Only the citations are reported as sources. Counting retrieved pages would
    credit a page that was fetched and ignored — the failure measured in *Cited
    but Unused* (arXiv 2611.17161), and the same mistake we already refuse to
    make for Yandex, where only `used` sources count. The retrieved list is
    kept so the caller can tell "searched and cited nothing" apart from "never
    searched", which are different answers about a brand's visibility.

    Text blocks are joined without a separator: the API splits one sentence
    across blocks at each citation boundary, so "Based on the results, " and
    "Acme was named first" are two blocks of one sentence, and a newline
    between them would invent a break the model did not write.
    """
    parts: list[str] = []
    cited: list[str] = []
    retrieved: list[str] = []
    for block in (data.get("content") or []):
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            if isinstance(block.get("text"), str):
                parts.append(block["text"])
            for c in (block.get("citations") or []):
                if isinstance(c, dict) and str(c.get("url", "")).startswith("http"):
                    cited.append(c["url"])
        elif kind == "web_search_tool_result":
            inner = block.get("content")
            # A failed search arrives in this slot as an error object rather
            # than a list of results, so the type check is load-bearing.
            if isinstance(inner, list):
                for r in inner:
                    if isinstance(r, dict) and str(r.get("url", "")).startswith("http"):
                        retrieved.append(r["url"])
    return ("".join(parts).strip(),
            list(dict.fromkeys(cited)),
            list(dict.fromkeys(retrieved)))


_claude_gate = asyncio.Semaphore(CLAUDE_CONCURRENCY)


async def ask_claude(prompt: str, country: str = "") -> str:
    """Claude, with Anthropic's own web_search tool.

    The same shape as the ChatGPT leg: one request, the model decides whether
    to search, and the answer comes back with citations attached to the
    sentences they support.

    An incomplete answer is reported as a failure rather than returned. The
    turn can stop early — `pause_turn` when the model wants another request to
    carry on searching, `max_tokens` when it runs out of room — and in both
    cases what arrives is the first half of a sentence about a brand. Scoring
    that would count "the answer was cut off before it got to you" as "you were
    not named", which is the one confusion this audit is built to refuse.
    """
    if not CLAUDE_ENABLED:
        MODEL_ERRORS["claude"] = "disabled"
        return ""

    tool: dict = {"type": CLAUDE_SEARCH_TOOL, "name": "web_search",
                  "max_uses": CLAUDE_MAX_SEARCHES}
    # Two letters or nothing. The API answers an unrecognised country code with
    # a 400, and that would take Claude out of every prompt in the run rather
    # than mislocalise one of them.
    code = (country or "").strip().upper()
    if len(code) == 2 and code.isalpha():
        tool["user_location"] = {"type": "approximate", "country": code}

    try:
        async with _claude_gate:
            async with httpx.AsyncClient(timeout=CLAUDE_TIMEOUT) as client:
                for attempt in range(CLAUDE_RETRIES + 1):
                    resp = await client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={"x-api-key": ANTHROPIC_API_KEY,
                                 "anthropic-version": ANTHROPIC_VERSION,
                                 "Content-Type": "application/json"},
                        json={"model": CLAUDE_MODEL,
                              "max_tokens": CLAUDE_MAX_TOKENS,
                              "tools": [tool],
                              "messages": [{"role": "user", "content": prompt}]},
                    )
                    # 429 is the rate limit; 529 is Anthropic's own "overloaded".
                    # Both mean later, neither means wrong, and a prompt dropped
                    # here is one the customer has already paid for and will
                    # never see. Every other status is answered on the first try.
                    if resp.status_code not in (429, 529):
                        break
                    if attempt == CLAUDE_RETRIES:
                        break
                    await asyncio.sleep(_retry_after(resp) or min(2 ** attempt, 8))
    except Exception as e:
        detail = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"Claude error {detail}")
        MODEL_ERRORS["claude"] = detail
        note_failure("claude", type(e).__name__)
        return ""

    if resp.status_code >= 400:
        detail = f"{resp.status_code}: {resp.text[:200]}"
        print(f"Claude error {detail}")
        MODEL_ERRORS["claude"] = detail
        note_failure("claude", f"HTTP {resp.status_code}")
        return ""

    data = resp.json()
    stop = data.get("stop_reason")
    if stop in ("pause_turn", "max_tokens"):
        # The limit is in the message, because the first time this fired the
        # reason on screen was "answer incomplete" and the fix was a number
        # nobody could see from there.
        detail = (f"answer incomplete (stop_reason={stop}"
                  + (f", max_tokens={CLAUDE_MAX_TOKENS}" if stop == "max_tokens" else "")
                  + ")")
        print(f"Claude {detail}")
        MODEL_ERRORS["claude"] = detail
        note_failure("claude", detail)
        return ""

    text, cited, retrieved = _claude_reply(data)
    if not text:
        MODEL_ERRORS["claude"] = f"answered with no text: {str(data)[:200]}"
        note_failure("claude", "answered with no text")
        return ""

    searches = (((data.get("usage") or {}).get("server_tool_use") or {})
                .get("web_search_requests", 0))
    if cited:
        text += "\n\nSources: " + " ".join(cited)

    # Logged, not treated as a failure. A model that answers without searching
    # is answering from memory, which is a real fact about how it treats this
    # brand rather than a fault — and a brand a model already knows needs
    # different work from one it has to look up. Worth a field of its own on
    # the answer later; for now it is in the log where it can be counted.
    print(f"Claude OK: {len(text)} chars, {searches} search(es), "
          f"{len(cited)} cited of {len(retrieved)} retrieved")
    MODEL_ERRORS.pop("claude", None)
    return text


def keyword_eligible(prompt: str) -> bool:
    """Whether this prompt can be asked about at all.

    The API rejects anything over 80 characters or 10 words, so a long
    conversational prompt is not "no data" — it never gets looked up. Checking
    here rather than letting the call fail keeps one bad prompt from costing the
    whole request.
    """
    p = (prompt or "").strip()
    return bool(p) and len(p) <= KEYWORD_MAX_CHARS and len(p.split()) <= KEYWORD_MAX_WORDS


async def prompt_keywords(prompts: list[str], language: str = "") -> dict[str, list[str]]:
    """Search phrases derived from conversational prompts.

    Asking Google how often "how to increase the number of customers in a retail
    chain" is searched returns nothing useful: it is too long for the API, and
    where it does fit, nobody types it. The phrase a person would actually
    search is shorter and flatter — "increase retail customers", "retail
    customer retention". Those have volume; the prompt does not.

    So the prompt is the thing we measure visibility on, and the derived phrase
    is the thing we measure demand on. They are not the same string and the
    response says which is which, because a volume shown against a prompt reads
    as "this many people typed this", and that would be false.

    Several phrases per prompt rather than one: a single phrase is a guess at
    which wording wins, and the point of asking is not to guess. One model call
    for the whole set — this is not worth a call per prompt.

    Returns {} on any failure, which puts the caller back on exact prompts
    rather than losing the column entirely.
    """
    usable = [p.strip() for p in prompts if p and p.strip()]
    if not usable:
        return {}

    listing = "\n".join(f"{i+1}. {p}" for i, p in enumerate(usable))
    lang_line = (f"Write the phrases in {language}.\n" if language else
                 "Write each phrase in the same language as its prompt.\n")
    instruction = (
        "Turn each conversational prompt below into the search phrases a person "
        "would actually type into Google when they want the same thing.\n\n"
        "Rules:\n"
        "- 2 to 3 phrases per prompt\n"
        "- each phrase 2 to 5 words, never a single word\n"
        "- drop filler: how, what, best, my, the, a\n"
        "- keep the product category in the phrase\n"
        "- no brand names unless the prompt names one\n"
        + lang_line +
        "\nAnswer with one line per prompt, in this exact format and nothing "
        "else:\n1. phrase one | phrase two | phrase three\n\n"
        f"Prompts:\n{listing}"
    )

    try:
        raw = await ask_openai(instruction, use_search=False)
    except Exception as e:
        print(f"keyword derivation failed: {e}")
        return {}
    if not raw.strip():
        print("keyword derivation returned nothing — falling back to exact prompts")
        return {}

    out: dict[str, list[str]] = {}
    for line in raw.splitlines():
        line = line.strip()
        num, _, rest = line.partition(".")
        if not num.strip().isdigit() or not rest.strip():
            continue
        idx = int(num.strip()) - 1
        if not 0 <= idx < len(usable):
            continue
        phrases = []
        for part in rest.split("|"):
            # The model is told 2-5 words; the API's own limits are the ones
            # that actually matter, so they are enforced here rather than
            # trusted there.
            part = part.strip().strip('"').lower()
            if part and keyword_eligible(part) and part not in phrases:
                phrases.append(part)
        if phrases:
            out[usable[idx]] = phrases[:3]

    print(f"keyword derivation: phrases for {len(out)} of {len(usable)} prompts")
    return out


async def keyword_volumes(prompts: list[str], country: str = "") -> dict:
    """Google search volume for the prompts that are short enough to ask about.

    One request for the whole set, because billing is per request. Returns a map
    keyed by the lowercased prompt — the API lowercases keywords, so matching the
    response back to the prompt has to as well.

    A prompt that is missing from the result, or carries a null volume, is left
    out of the map entirely rather than stored as zero. Zero means "nobody
    searches this", and that is a different statement from "Google has no data",
    which is what a null actually means.
    """
    if not KEYWORD_VOLUME_ENABLED or dataforseo_locked():
        return {}

    code = (country or "").upper()
    # A market the vendor does not sell is not a market it can report volume
    # for. Asked anyway, `dataforseo_market` falls back to the United States
    # and the panel fills with American search volume under a Russian audit's
    # heading — the failure that function's own warning describes, printed on
    # every Russian run and acted on by nobody. Two billable requests per run
    # bought it.
    #
    # Returning nothing is the honest answer. The panel already knows how to
    # be empty: a prompt with no data is left out rather than stored as zero,
    # because zero claims nobody searches it.
    if code and code not in DATAFORSEO_LOCATIONS:
        print(f"keyword volume: no search-volume data for {code}; "
              f"the vendor does not sell this market, so none is reported")
        return {}

    eligible = [p for p in prompts if keyword_eligible(p)]
    if not eligible:
        print("keyword volume: no prompt is short enough to look up")
        return {}

    location, language = dataforseo_market(country)
    loc_code = DATAFORSEO_LOCATION_CODES.get(code)

    # Request shapes, most likely first, tried until one answers.
    #
    # Production said `40501 Invalid Field: 'location_name'` AND
    # `40501 Invalid Field: 'location_code'` for the same endpoint, which rules
    # out the naming of the place as the cause: both spellings were refused.
    # What every refused body had in common was no language. This endpoint wants
    # the pair, and its validator complains about the first field it reaches.
    #
    # The comment that used to sit here said language_code was withheld on
    # purpose because DataForSEO warns it makes Google return nulls. That
    # warning belongs to a different endpoint, and obeying it here cost the
    # whole column. A null volume is a row we drop; an invalid request is every
    # row gone.
    #
    # Keeping the languageless shapes at the bottom rather than deleting them:
    # if the pair is ever wrong for some market, the old behaviour is still
    # reachable instead of the column vanishing again.
    shapes: list[dict] = []
    if loc_code:
        shapes.append({"location_code": loc_code, "language_code": language})
    shapes.append({"location_name": location, "language_code": language})
    if loc_code:
        shapes.append({"location_code": loc_code})
    shapes.append({"location_name": location})

    # Every rejected attempt is still a request from a datacentre IP, and this
    # account has been suspended once for exactly that. So the ladder is climbed
    # on the current endpoint only, and the legacy path gets a single try with
    # the best shape rather than a second full sweep.
    attempts = [(KEYWORD_VOLUME_PATHS[0], s) for s in shapes]
    attempts += [(p, shapes[0]) for p in KEYWORD_VOLUME_PATHS[1:]]

    for path, place in attempts:
        body = [{"keywords": eligible[:700], **place}]
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(f"https://api.dataforseo.com{path}",
                                         auth=(DATAFORSEO_LOGIN, DATAFORSEO_PASSWORD),
                                         json=body)
            if resp.status_code >= 400:
                print(f"keyword volume {resp.status_code} on {path} with {place}: {resp.text[:200]}")
                if resp.status_code in (401, 402, 403, 429):
                    # Not a wrong path — a refused account. Trying the other
                    # path doubles the rejected attempts for no chance of
                    # success.
                    _lock_dataforseo(dataforseo_reason(resp))
                    return {}
                continue
            data = resp.json()
            task = (data.get("tasks") or [{}])[0]
            if task.get("status_code", 20000) >= 40000:
                print(f"keyword volume task failed on {path} with {place}: "
                      f"{task.get('status_code')} "
                      f"{task.get('status_message', '')[:200]}")
                if task.get("status_code") in DATAFORSEO_FATAL:
                    _lock_dataforseo(f"{task.get('status_code')} "
                                     f"{task.get('status_message', '')[:200]}".strip())
                    return {}
                continue

            out: dict = {}
            for item in (task.get("result") or []):
                if not isinstance(item, dict):
                    continue
                kw = (item.get("keyword") or "").strip().lower()
                vol = item.get("search_volume")
                if kw and isinstance(vol, int):
                    out[kw] = {"search_volume": vol,
                               "competition": item.get("competition"),
                               "cpc": item.get("cpc")}
            print(f"keyword volume: {len(out)} of {len(eligible)} eligible prompts "
                  f"have data ({len(prompts) - len(eligible)} too long to ask) "
                  f"via {path} with {place}")
            return out
        except Exception as e:
            print(f"keyword volume error on {path}: {e}")
            continue
    return {}


async def ask_ai_overview(prompt: str, country: str = "") -> str:
    """The AI Overview Google shows for this query, via DataForSEO.

    Not a model and not an API Google offers: a real search is run and the block
    is parsed out of the page. Which means two things the other entries in the
    registry do not have.

    An empty answer here is ordinary, not a failure. Google shows an AI Overview
    for only some queries — informational and longer ones most of all — so a
    prompt that triggers none returns "". That is "no overview existed", not
    "the overview did not name you", and the scoring already drops an empty
    answer out of the denominator rather than counting it against the brand.

    And the prompt is sent as a search query, because that is what it becomes.
    A conversational prompt that reads well to a chat model may produce no
    overview at all here; that is a fact about the query, and the audit should
    show it rather than hide it.
    """
    global AI_OVERVIEW_VENDOR
    # The vendor is chosen by the market, not by configuration. DataForSEO for
    # every country it sells, which is all of them bar two, and Bright Data
    # only where it cannot answer — so nothing about an existing market's
    # numbers changes, and Russia stops being unmeasurable because of a
    # supplier's commercial footprint.
    code = (country or "").strip().upper()
    if code and code not in DATAFORSEO_LOCATIONS:
        AI_OVERVIEW_VENDOR = "brightdata"
        return await _ask_brightdata_overview(prompt, code)

    AI_OVERVIEW_VENDOR = "dataforseo"
    if not AI_OVERVIEW_ENABLED:
        MODEL_ERRORS["ai_overview"] = "disabled"
        return ""
    return await _ask_serp_summary(
        model="ai_overview", label="AI Overview", engine="Google",
        endpoint="https://api.dataforseo.com/v3/serp/google/organic/live/advanced",
        # Without this the overview is missing from the response even when
        # Google shows one on the page. Google's own parameter; Bing neither
        # needs nor documents it.
        extra={"load_async_ai_overview": True},
        prompt=prompt, country=country)


async def ask_copilot(prompt: str, country: str = "") -> str:
    """The Copilot summary Bing shows for this query, via DataForSEO.

    Everything in `ask_ai_overview`'s docstring applies here: not a model, not
    an API Microsoft offers, a real search parsed out of the page, and an empty
    answer meaning "no summary existed" rather than "you were not named".

    What this measures is the Copilot summary on a Bing results page, not the
    Copilot app at copilot.microsoft.com, which has no public API. Same engine
    and same grounding, different surface. The interface says so, because a
    number is only honest if what it counts is written next to it.
    """
    if not COPILOT_ENABLED:
        MODEL_ERRORS["copilot"] = "disabled"
        return ""
    return await _ask_serp_summary(
        model="copilot", label="Copilot", engine="Bing",
        endpoint="https://api.dataforseo.com/v3/serp/bing/organic/live/advanced",
        extra={}, prompt=prompt, country=country)


async def ask_ai_mode(prompt: str, country: str = "") -> str:
    """Google's AI Mode answer for this prompt, via DataForSEO.

    A different product from the AI Overview block, with its own endpoint and
    its own answers: AI Mode is Google's conversational search, and it takes
    the prompt as written rather than needing it cut down to a search phrase.
    Up to 700 characters, which every prompt this audit writes fits inside.

    That is why it is scored with the assistants and Copilot is not. The
    question put to it is the question put to them.
    """
    if not AI_MODE_ENABLED:
        MODEL_ERRORS["ai_mode"] = "disabled"
        return ""
    if len(prompt) > 700:
        # Said out loud rather than truncated. A silently shortened question is
        # a different question, and the answer would be filed under the one we
        # meant to ask.
        MODEL_ERRORS["ai_mode"] = f"prompt is {len(prompt)} chars; the limit is 700"
        note_failure("ai_mode", "prompt too long")
        return ""
    return await _ask_serp_summary(
        model="ai_mode", label="AI Mode", engine="Google",
        endpoint="https://api.dataforseo.com/v3/serp/google/ai_mode/live/advanced",
        extra={}, prompt=prompt, country=country)


def _yandex_merge(data) -> dict:
    """One response object, whether the endpoint sent one or a stream of them.

    `v2/gen/search` streams: the body can be a JSON array of chunks rather
    than a single object, and then `data.get(...)` raises `'list' object has
    no attribute 'get'` on the first field anyone reads. Which it did, three
    prompts out of three, after the rate limiting was fixed and the prompts
    finally got far enough to crash.

    Two guesses about this endpoint's shape have now been wrong, so this one
    assumes as little as it can and says what it saw.

    Text is appended unless a chunk already contains what we have, in which
    case it replaces it — that covers a stream of deltas and a stream of
    cumulative snapshots without having to know which this is. Sources and
    sub-queries are unioned in arrival order. A refusal anywhere refuses the
    whole answer, because a stream that declined partway did decline.
    """
    if isinstance(data, dict):
        return data
    if not isinstance(data, list):
        print(f"Yandex: response was {type(data).__name__}, not an object or a stream")
        return {}

    print(f"Yandex: response arrived as a stream of {len(data)} chunk(s)")
    merged: dict = {"sources": [], "searchQueries": []}
    text = ""
    seen_sources: set = set()
    seen_queries: set = set()
    for chunk in data:
        if not isinstance(chunk, dict):
            continue
        if chunk.get("isAnswerRejected"):
            merged["isAnswerRejected"] = True
        # Unstripped: a delta's trailing space is the space between two words,
        # and stripping each piece before joining produced "ВМосквеесть".
        piece = _yandex_content(chunk.get("message"))
        if piece:
            # Cumulative snapshots replace; deltas append. Checking which
            # costs one comparison and removes the need to know.
            text = piece if text and piece.startswith(text) else text + piece
        for s in (chunk.get("sources") or []):
            key = s.get("url") if isinstance(s, dict) else str(s)
            if key and key not in seen_sources:
                seen_sources.add(key)
                merged["sources"].append(s)
        for q in (chunk.get("searchQueries") or []):
            key = q.get("text") if isinstance(q, dict) else str(q)
            if key and key not in seen_queries:
                seen_queries.add(key)
                merged["searchQueries"].append(q)
    merged["message"] = {"content": text}
    return merged


def _yandex_text(data: dict) -> str:
    """The generated answer, whichever shape this response put it in.

    Written as `(data.get("message") or {}).get("content")`, which crashed on
    the first live Russian run with `'list' object has no attribute 'get'`:
    `message` sometimes arrives as a list rather than an object. The `or {}`
    guarded against the field being absent and did nothing about it being a
    different type, which is the more common way a vendor's response surprises
    you.

    Worse than the crash was where it landed. The exception was caught by the
    wrapper and filed as a model failure, so a prompt Yandex may well have
    answered was counted as unmeasured — our own parser's blind spot wearing
    the costume this codebase keeps having to strip off.

    So: a message may be an object or a list of them, and a content may be a
    string or a list of parts. Every shape is read, nothing is assumed, and an
    unreadable one returns empty rather than raising — the caller already
    knows what to do with empty, and it does not know what to do with an
    AttributeError.
    """
    return _yandex_content(data.get("message")).strip()


def _yandex_content(message) -> str:
    """The text inside a message, unstripped, whatever it is wrapped in.

    Separate from `_yandex_text` because the stream merge needs it without
    the strip: a delta's trailing space is the space between two words, and
    stripping each fragment before joining them produced "ВМосквеесть".
    """
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        return _yandex_content(message.get("content"))
    if isinstance(message, list):
        return "".join(_yandex_content(part) for part in message)
    return ""


async def ask_yandex(prompt: str, country: str = "") -> str:
    """Yandex's generative answer for this prompt, from Yandex Cloud.

    The prompt goes in as written — the endpoint takes chat messages, not a
    search phrase, so this is asked the same question the assistants are and
    is scored beside them.

    Two things arrive here that no other surface in this audit provides.

    Each source carries a `used` flag: Yandex says which of the documents it
    read actually went into the answer. Everywhere else, "cited" and "used"
    are the same word and the difference is unmeasurable — the distinction a
    paper published this month found fails for up to one claim in seven. Here
    the vendor simply tells us, so the answer carries only the documents it
    says it used, and the rest are counted as read.

    And `searchQueries` returns the queries the model rewrote the prompt into.
    That is query fan-out, visible: the sub-questions a page actually has to
    answer to be found. It is stored on the row for the interface to show.

    What this is not: a guarantee of what a person sees on yandex.ru. Yandex
    documents no equivalence between this endpoint and the live results page,
    and nobody should claim one. It is the same engine answering the same
    question through the door Yandex opened.
    """
    if not YANDEX_ENABLED:
        MODEL_ERRORS["yandex"] = "disabled"
        return ""
    search_type = YANDEX_SEARCH_TYPES.get((country or "").upper(), "SEARCH_TYPE_COM")
    try:
        for attempt in range(YANDEX_RETRIES + 1):
            await _yandex_slot()
            async with httpx.AsyncClient(timeout=YANDEX_TIMEOUT) as client:
                resp = await client.post(
                    "https://searchapi.api.cloud.yandex.net/v2/gen/search",
                    headers={"Authorization": f"Api-Key {YANDEX_API_KEY}",
                             "Content-Type": "application/json"},
                    json={"messages": [{"content": prompt[:16384], "role": "ROLE_USER"}],
                          "folderId": YANDEX_FOLDER_ID,
                          "searchType": search_type,
                          "fixMisspell": True},
                )
            if resp.status_code != 429:
                break
            # The pacing above should keep us inside the window, but the quota
            # is organisation-wide and this process is not the only thing that
            # can spend it. Waiting is the whole fix: a 429 is the one failure
            # where the same request later is certain to be the right move,
            # and dropping it loses a prompt already paid for in attention.
            if attempt == YANDEX_RETRIES:
                break
            await asyncio.sleep(_retry_after(resp) or min(2 ** attempt, 8))
        if resp.status_code >= 400:
            note = f"{resp.status_code}: {resp.text[:200]}"
            print(f"Yandex {note}")
            MODEL_ERRORS["yandex"] = note
            note_failure("yandex",
                         "rate limited (429)" if resp.status_code == 429
                         else f"HTTP {resp.status_code}")
            return ""
        # Normalised before anything reads a field off it. The endpoint can
        # answer with one object or a stream of them, and every reader below
        # was written for the first.
        data = _yandex_merge(resp.json())

        # A refusal is not an absence of an answer and not an absence of the
        # brand. Recorded as what it is, so it cannot be read as "nobody was
        # named here".
        if data.get("isAnswerRejected"):
            MODEL_ERRORS["yandex"] = "the model declined to answer this prompt"
            note_failure("yandex", "answer rejected")
            print(f"Yandex declined: {prompt[:60]!r}")
            return ""

        text = _yandex_text(data)
        sources = [s for s in (data.get("sources") or []) if isinstance(s, dict)]
        # `used` is absent on older responses; treat a missing flag as used,
        # since dropping a real citation is the costlier mistake.
        used = [s for s in sources if s.get("used", True)]
        urls = [clean_source_url(s["url"]) for s in used
                if str(s.get("url", "")).startswith("http")]
        urls = [u for u in urls if u and not is_search_page(u) and not is_not_a_page(u)]

        queries = [q.get("text", "") for q in (data.get("searchQueries") or [])
                   if isinstance(q, dict) and q.get("text")]
        if queries:
            YANDEX_QUERIES[prompt] = queries

        MODEL_ERRORS.pop("yandex", None)
        if not text:
            MODEL_ABSENT.setdefault("yandex", set()).add(prompt)
            print(f"Yandex: no generated answer for {prompt[:60]!r}")
            return ""
        if urls:
            text += "\n\nSources: " + " ".join(dict.fromkeys(urls))
        print(f"Yandex OK: {len(text)} chars, {len(urls)} used of "
              f"{len(sources)} read, {len(queries)} sub-queries")
        return text
    except Exception as e:
        print(f"Yandex error: {e}")
        MODEL_ERRORS["yandex"] = str(e)[:300]
        note_failure("yandex", type(e).__name__)
        return ""


async def _ask_serp_summary(*, model: str, label: str, engine: str,
                            endpoint: str, extra: dict,
                            prompt: str, country: str) -> str:
    """The AI summary a search engine shows for a query, whichever engine.

    Shared rather than copied. Google's version and Bing's differ by a URL and
    one parameter, and this codebase has spent today paying for the alternative:
    three hand-written copies of a country list that drifted until two markets
    silently resolved to the wrong one. A second copy of ninety lines of error
    handling would drift the same way, and the drift would be in the part that
    decides whether a quota failure reads as "no summary for this query".
    """
    location, language = dataforseo_market(country)
    try:
        async with _dataforseo_gate:
            # Checked inside the gate, not before it: a prompt that waited its
            # turn must see a refusal that arrived while it waited.
            locked = dataforseo_locked()
            if locked:
                MODEL_ERRORS[model] = locked
                return ""
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    endpoint,
                    auth=(DATAFORSEO_LOGIN, DATAFORSEO_PASSWORD),
                    json=[{"keyword": prompt,
                           "location_name": location,
                           "language_code": language,
                           "device": "desktop",
                           **extra}],
                )
        if resp.status_code >= 400:
            detail = dataforseo_reason(resp)
            print(f"{label} error {detail}")
            MODEL_ERRORS[model] = detail
            note_failure(model, f"HTTP {resp.status_code}")
            if resp.status_code in (401, 402, 403, 429):
                _lock_dataforseo(detail)
                print(f"{label}: credentials refused, not calling again this run")
            return ""
        data = resp.json()

        # DataForSEO reports per-task failures inside a 200, so the status code
        # alone would read a quota problem as "no summary for this query".
        tasks = data.get("tasks") or []
        if not tasks:
            MODEL_ERRORS[model] = f"no tasks in response: {str(data)[:200]}"
            note_failure(model, "no tasks in response")
            return ""
        task = tasks[0]
        if task.get("status_code", 20000) >= 40000:
            detail = f"{task.get('status_code')}: {task.get('status_message', '')[:200]}"
            print(f"{label} task failed {detail}")
            MODEL_ERRORS[model] = detail
            note_failure(model, f"task {task.get('status_code')}")
            # A per-task failure about the account, not about this query, must
            # stop the remaining prompts too.
            if task.get("status_code") in DATAFORSEO_FATAL:
                _lock_dataforseo(detail)
                print(f"{label}: account refused, not calling again this run")
            return ""

        text, urls, saw_item = _parse_ai_overview(task)
        MODEL_ERRORS.pop(model, None)
        if not text:
            if saw_item:
                # The engine DID draw a summary and we read nothing out of it.
                # That is a fault in this code, and calling it absence would
                # file our own blind spot under "nothing to measure" — which is
                # exactly what happened when Bing's `snippet` went unread for a
                # whole run, with the log agreeing. So it is an error, loudly,
                # and it stays out of the absent count.
                detail = (f"{engine} returned an ai_overview item but no text "
                          f"could be read from it - parser gap, not absence")
                print(f"{label}: {detail} ({prompt[:60]!r})")
                MODEL_ERRORS[model] = detail
                note_failure(model, "summary present but unread")
                return ""
            # Recorded, not just logged. Until now this fact lived in the
            # deploy log and nowhere else, so the only way to tell a query the
            # engine draws no summary for from one we failed to fetch was to
            # open a shell on the server.
            MODEL_ABSENT.setdefault(model, set()).add(prompt)
            print(f"{label}: {engine} returned no ai_overview item for {prompt[:60]!r}")
            return ""
        if urls:
            text += "\n\nSources: " + " ".join(urls)
        print(f"{label} OK: {len(text)} chars, {len(urls)} references")
        return text
    except Exception as e:
        print(f"{label} error: {e}")
        MODEL_ERRORS[model] = str(e)[:300]
        note_failure(model, type(e).__name__)
        return ""


# The bold Google draws on the words that matched the query, which Bright Data
# writes into the text as literal markers.
#
# They are localised, so this list is what we have seen rather than what
# exists. Russian came first because Russia is why this vendor is here at all.
_HIGHLIGHT_MARKERS = re.compile(
    r"\[\s*(?:Начало|Конец)\s+выделения\s*\]"
    r"|\[\s*(?:Start|End)\s+of\s+highlight\s*\]",
    re.IGNORECASE)

# A marker we have not seen before, recognised by shape rather than by words:
# letters and spaces only, short, and appearing more than once in the same
# answer. Prose does use brackets, but a bracketed phrase of nothing but
# letters that repeats inside one AI Overview is structure, not writing.
_MARKER_SHAPED = re.compile(r"\[[^\[\]\d]{3,40}\]")


def _strip_highlight_markers(text: str) -> str:
    """Remove Google's highlight markers, leaving the whitespace alone.

    This matters more than it looks. Bright Data inserts the marker where the
    bold starts, which Google puts around the words that matched the query —
    in a brand audit, around the brand names. It lands mid-word:

        'В Москве работ [Начало выделения] ает множество'

    Left in, a brand could arrive as 'WARPO [Начало выделения] INT' and be
    recorded as not mentioned in an answer that mentions it in bold. The one
    outcome this audit must never produce.

    The whitespace is deliberately NOT collapsed across the gap. Removing the
    marker leaves 'WARPO  INT', and `brand_in_text` ignores spaces on both
    sides, so it matches 'WARPOINT' anyway. Trying to decide which spaces were
    real would be guesswork — 'в [маркер] Москве [маркер] есть' needs its
    spaces kept and 'работ [маркер] ает' needs them gone, and nothing in the
    text says which is which. Leaving them costs a doubled space in the stored
    prose and costs the measurement nothing.
    """
    if not text:
        return text
    cleaned = _HIGHLIGHT_MARKERS.sub(" ", text)
    # Anything marker-shaped that survived is a localisation we have not met.
    # Stripped when it repeats, because a repeat is evidence of structure, and
    # logged either way so the next language is a line in the log rather than
    # a brand that silently stopped being found.
    unknown = [m for m in set(_MARKER_SHAPED.findall(cleaned))
               if cleaned.count(m) > 1]
    for m in unknown:
        print(f"Bright Data: unrecognised highlight marker {m!r}, stripping it")
        cleaned = cleaned.replace(m, " ")
    return cleaned


def _parse_brightdata_overview(block: dict) -> tuple[str, list[str]]:
    """The prose and the cited pages out of Bright Data's `ai_overview`.

    Shaped nothing like DataForSEO's, so it gets its own reader rather than a
    branch inside the other one. Checked against a real response for a Russian
    query, not against a fixture: the last parser written from an assumed
    shape read Google's field names off a Bing response and reported a working
    engine as silent for a whole run.

        ai_overview
          texts[]       {type, snippet, links[{link}], image{...}}
          references[]  {href, title, index}

    Sources come from both places, deduplicated. `references` are the cards
    Google shows beneath the answer; `links` are inside the prose. Both are
    pages the overview pointed at, and the DataForSEO path already counts its
    references the same way — the two markets have to mean the same thing by
    "source" or they cannot be compared.

    Images are skipped without a special case: they arrive as `data:` URIs and
    the http check drops them.
    """
    parts: list[str] = []
    urls: list[str] = []
    for item in (block.get("texts") or []):
        if not isinstance(item, dict):
            continue
        snippet = item.get("snippet")
        if isinstance(snippet, str) and snippet.strip():
            parts.append(_strip_highlight_markers(snippet).strip())
        for link in (item.get("links") or []):
            if isinstance(link, dict) and str(link.get("link", "")).startswith("http"):
                urls.append(link["link"])
    for ref in (block.get("references") or []):
        if isinstance(ref, dict) and str(ref.get("href", "")).startswith("http"):
            urls.append(ref["href"])
    return ("\n\n".join(p for p in parts if p).strip(),
            list(dict.fromkeys(urls)))


async def _ask_brightdata_overview(prompt: str, country: str) -> str:
    """Google's AI Overview through Bright Data, for a market DataForSEO lacks.

    Same contract as `_ask_serp_summary`: the prose with a Sources block, or
    an empty string with the reason recorded — in MODEL_ABSENT when Google drew
    nothing, in MODEL_ERRORS when we could not read what it drew.
    """
    if not BRIGHTDATA_ENABLED:
        MODEL_ERRORS["ai_overview"] = "no vendor for this market"
        return ""

    code = (country or "US").strip().upper()
    lang = DATAFORSEO_LANGUAGES.get(code, DATAFORSEO_DEFAULT_LANGUAGE)
    # `q` first: the vendor documents that parameters placed before it slow the
    # response and lower the success rate. `brd_ai_overview=2` asks Google
    # harder for the block and costs 5-10 seconds. One domain for every market
    # — Google serves all results through google.com now and routes the rest,
    # so the country lives in `gl`, never in the TLD.
    url = ("https://www.google.com/search?q=" + quote(prompt, safe="")
           + f"&gl={code.lower()}&hl={lang}&brd_json=1&brd_ai_overview=2")
    try:
        async with httpx.AsyncClient(timeout=BRIGHTDATA_TIMEOUT) as client:
            resp = await client.post(
                "https://api.brightdata.com/request",
                headers={"Authorization": f"Bearer {BRIGHTDATA_API_KEY}",
                         "Content-Type": "application/json"},
                json={"zone": BRIGHTDATA_ZONE, "url": url, "format": "raw"},
            )
    except Exception as e:
        detail = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"AI Overview (Bright Data) error {detail}")
        MODEL_ERRORS["ai_overview"] = detail
        note_failure("ai_overview", type(e).__name__)
        return ""

    if resp.status_code >= 400:
        detail = f"{resp.status_code}: {resp.text[:200]}"
        print(f"AI Overview (Bright Data) error {detail}")
        MODEL_ERRORS["ai_overview"] = detail
        note_failure("ai_overview", f"HTTP {resp.status_code}")
        return ""

    try:
        data = resp.json()
    except Exception:
        # `brd_json=1` should make this JSON. Raw HTML here means the zone is
        # configured for it, and parsing Google's markup ourselves is exactly
        # what this path exists to avoid.
        detail = "response was not JSON - is the zone's data format Full JSON?"
        print(f"AI Overview (Bright Data): {detail}")
        MODEL_ERRORS["ai_overview"] = detail
        note_failure("ai_overview", "not json")
        return ""

    block = data.get("ai_overview")
    MODEL_ERRORS.pop("ai_overview", None)
    if not isinstance(block, dict) or not block:
        MODEL_ABSENT.setdefault("ai_overview", set()).add(prompt)
        print(f"AI Overview (Bright Data): Google drew no overview for {prompt[:60]!r}")
        return ""

    text, urls = _parse_brightdata_overview(block)
    if not text:
        # Present and unread, which is our fault and must not be filed as
        # absence. The same distinction the DataForSEO path makes, for the
        # same reason it had to be added there.
        detail = ("Bright Data returned an ai_overview block but no text could "
                  "be read from it - parser gap, not absence")
        print(f"AI Overview (Bright Data): {detail} ({prompt[:60]!r})")
        MODEL_ERRORS["ai_overview"] = detail
        note_failure("ai_overview", "summary present but unread")
        return ""

    if urls:
        text += "\n\nSources: " + " ".join(urls)
    print(f"AI Overview (Bright Data) OK: {len(text)} chars, {len(urls)} references")
    return text


def _parse_ai_overview(task: dict) -> tuple[str, list[str], bool]:
    """The summary's prose and the pages it cites, out of a SERP response.

    Read defensively: this is a parsed page, not a documented model output, and
    the shape changes when the engine changes the block.

    Google and Bing both put their summary in an `ai_overview` item, which is
    what made sharing this function look safe. One level down they do not
    agree. Google writes prose into `markdown` or `text`; Bing's
    `ai_overview_organic_element` carries a `snippet` beside its title and url,
    and has no `text` field at all.

    Reading only Google's two field names returned an empty string for every
    Bing summary, and an empty string here means "the engine drew no summary" —
    so a working Copilot reported ten queries in ten as nothing to measure.
    The item type matched, the fields did not, and the failure wore the exact
    costume this codebase keeps having to strip off: absent, when the truth was
    present and unread.
    """
    parts: list[str] = []
    urls: list[str] = []
    # Whether the engine drew a summary at all, which is a different fact from
    # whether we managed to read one. Returned so the caller can tell the two
    # apart; conflating them is how a working Copilot was reported as ten
    # queries with nothing to measure, and how the log agreed with it.
    saw_item = False
    for result in (task.get("result") or []):
        for item in ((result or {}).get("items") or []):
            if not isinstance(item, dict) or item.get("type") != "ai_overview":
                continue
            saw_item = True
            for el in (item.get("items") or []):
                if not isinstance(el, dict):
                    continue
                # Bing's element for a page the summary drew on. Its url is a
                # citation in every sense the audit means, and dropping it
                # would undercount exactly the brands Copilot does name.
                if str(el.get("url", "")).startswith("http"):
                    urls.append(el["url"])

                # A reference is a source, not the answer.
                #
                # Google's AI Mode lists each cited page as an
                # `ai_overview_reference` whose `text` is a snippet OF THAT
                # PAGE, not a sentence the model wrote. Folding it into the
                # answer body would count a brand named on a source page as a
                # brand the model named — a false "you were mentioned", which
                # is the worst direction for this product to be wrong in. The
                # url is taken above; the prose is not.
                if str(el.get("type", "")).endswith("_reference"):
                    continue

                # `snippet` is Bing's; `title` carries meaning there too, since
                # a Copilot element is a titled extract rather than a run of
                # prose. Both are kept because a brand is as likely to be named
                # in the heading as in the sentence under it.
                chunk = el.get("markdown") or el.get("text") or el.get("snippet") or ""
                title = el.get("title") or ""
                if title and chunk and title not in chunk:
                    chunk = f"{title}. {chunk}"
                elif not chunk:
                    chunk = title
                if chunk:
                    parts.append(chunk)
                for link in (el.get("links") or []):
                    if isinstance(link, dict) and str(link.get("url", "")).startswith("http"):
                        urls.append(link["url"])
            for ref in (item.get("references") or []):
                if isinstance(ref, dict) and str(ref.get("url", "")).startswith("http"):
                    urls.append(ref["url"])
    return ("\n\n".join(p for p in parts if p).strip(),
            list(dict.fromkeys(urls)), saw_item)


def search_tool(country: str = "") -> dict:
    """Web search results are location-influenced, so the same query returns
    different sources in London and Moscow. Without this the audit measures
    whatever market OpenAI defaults to, not the client's."""
    tool: dict = {"type": "web_search"}
    if country:
        tool["user_location"] = {"type": "approximate", "country": country.upper()}
    return tool


def _collect_response_urls(response) -> list[str]:
    """Pull cited URLs out of a Responses API result. These annotations are far
    more reliable than regexing URLs out of prose, and they include sources the
    model consulted but didn't render as a visible link."""
    urls: list[str] = []
    try:
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                for ann in getattr(content, "annotations", []) or []:
                    url = getattr(ann, "url", None)
                    if url:
                        urls.append(url)
    except Exception as e:
        print(f"Annotation parse warning: {e}")
    return urls

async def ask_openai(prompt: str, use_search: bool = False, country: str = "") -> str:
    """use_search=True runs the audit prompt with live web search (what a real
    user's ChatGPT query does). Utility calls (category lookup, prompt
    generation, recommendations) don't need search, so they skip it."""
    if not use_search:
        last_error = None
        for model in [OPENAI_UTILITY_MODEL] + OPENAI_UTILITY_FALLBACKS:
            try:
                response = await openai_client().responses.create(
                    model=model,
                    input=prompt,
                    max_output_tokens=MAX_ANSWER_TOKENS,
                )
                return response.output_text or ""
            except Exception as e:
                last_error = e
                print(f"OpenAI utility error on {model}: {e}")
                continue
        MODEL_ERRORS["chatgpt"] = str(last_error)[:300]
        return ""

    last_error = None
    for model in [OPENAI_SEARCH_MODEL] + OPENAI_SEARCH_FALLBACKS:
        try:
            response = await openai_client().responses.create(
                model=model,
                tools=[search_tool(country)],
                input=prompt,
                max_output_tokens=MAX_ANSWER_TOKENS,
            )
            text = response.output_text or ""
            # Append cited URLs so downstream link extraction sees every source,
            # not just the ones the model happened to inline in the prose.
            urls = _collect_response_urls(response)
            if urls:
                text += "\n\nSources: " + " ".join(dict.fromkeys(urls))
            print(f"OpenAI OK ({model}): {len(text)} chars, {len(urls)} cited urls")
            MODEL_ERRORS.pop("chatgpt", None)
            return text
        except Exception as e:
            last_error = e
            print(f"OpenAI error on {model}: {e}")
            continue

    MODEL_ERRORS["chatgpt"] = str(last_error)[:300]
    return ""


# Every model takes (prompt, country) so run_prompt does not have to know which
# one it is calling. Registered here, after the functions exist, and keyed by the
# registry — a model declared in MODEL_SWITCHES with no entry here would be
# selected, counted in the denominator and never asked anything, which is the
# one failure mode the registry exists to prevent.
ASK.update({
    "chatgpt": lambda prompt, country: ask_openai(prompt, use_search=True, country=country),
    "gemini": lambda prompt, country: ask_gemini(prompt, country=country),
    "perplexity": lambda prompt, country: ask_perplexity(prompt, country=country),
    "claude": lambda prompt, country: ask_claude(prompt, country=country),
    "deepseek": lambda prompt, country: ask_deepseek(prompt, country=country),
    "ai_overview": lambda prompt, country: ask_ai_overview(prompt, country=country),
    "copilot": lambda prompt, country: ask_copilot(prompt, country=country),
    "ai_mode": lambda prompt, country: ask_ai_mode(prompt, country=country),
    "yandex": lambda prompt, country: ask_yandex(prompt, country=country),
})
assert set(ASK) == set(ALL_MODELS), (
    f"registry and ASK disagree: {set(ALL_MODELS) ^ set(ASK)}")
assert set(MODEL_VERSIONS) == set(ALL_MODELS), (
    f"registry and MODEL_VERSIONS disagree: {set(ALL_MODELS) ^ set(MODEL_VERSIONS)}")
# Subset, not equality, unlike the two above. Every model must have a market
# rule — a model without one would quietly be allowed everywhere — but a rule
# for a model that does not exist yet is harmless, and allowing it keeps this
# change independent of whichever model lands next.
assert set(ALL_MODELS) <= set(MODEL_MARKETS), (
    f"models with no market rule: {set(ALL_MODELS) - set(MODEL_MARKETS)}")


async def enrich_brand(brand: str, description: str = "", website: str = "") -> dict:
    """Work out which market this brand competes in.

    Order matters: the site is the most reliable source, a typed description
    next, the model's own recall last. Asking the model to recall a small brand
    it has never seen is how categories came back as "Unknown".
    """
    clean_brand = brand
    if brand.startswith("http"):
        clean_brand = extract_brand_from_url(brand)

    site_url = website or (brand if brand.startswith("http") else "")
    site_text, site_reason = await fetch_site_text(site_url)

    if site_text:
        source = "site"
        context = (f"Brand: {clean_brand}\n"
                   f"Text from their website:\n{site_text}")
        if description:
            context += f"\n\nWhat the owner says they do: {description}"
    elif description:
        source = "description"
        context = f"Brand: {clean_brand}\nDescription: {description}"
        if site_reason:
            print(f"  site not readable: {site_reason}")
    else:
        source = "model_knowledge"
        if site_reason:
            print(f"  site not readable: {site_reason}")
        context = (f"Brand: {clean_brand}\n"
                   "Identify this company from your own knowledge. If you do not "
                   'recognise it, set known to false and category to "Unknown".')

    response = await ask_openai(context + """

Identify the exact product category buyers would search for. Be narrow and concrete:
name the market this product actually competes in, not a broader adjacent one.
For example "AI search visibility tracking (GEO)" is a different market from
"social media monitoring" - do not substitute one for the other.

Answer in JSON only, no other text:
{"category": "narrow buyer-facing category, 2-5 words", "known": true or false, "clean_name": "the brand name as commonly known"}""")

    try:
        import json
        clean = response.strip().replace("```json", "").replace("```", "").strip()
        data = json.loads(clean)
        data["original_brand"] = brand
        data["clean_brand"] = data.get("clean_name", clean_brand)
        data["category_source"] = source
        # A category we could not actually determine should say so rather than
        # quietly becoming a guess the prompts are then built on.
        if not data.get("category") or data["category"].lower() in ("unknown", "n/a"):
            data["category"] = "Unknown"
            data["needs_description"] = source != "description"
            data["site_issue"] = site_reason
        return data
    except Exception:
        return {"category": description or "Unknown",
                "known": False,
                "original_brand": brand,
                "clean_brand": clean_brand,
                "category_source": source,
                "needs_description": not description,
                "site_issue": site_reason}


PROMPT_CACHE: dict[str, list[dict]] = {}

# What the audit asks, and in what proportion. Only 'brand' style queries were
# being generated before, which is why the audit kept surfacing vendor docs
# instead of independent write-ups.


# The six kinds of query the audit asks, and in what proportion. Weights must
# add up to 1.0, and the LAST entry absorbs the rounding in split_counts(), so
# the smallest share goes last. At PROMPT_COUNT=20 this gives 5/4/4/3/2/2.
PROMPT_MIX = [
    ("comparison", 0.25),
    ("commercial", 0.20),
    ("problem",    0.20),
    ("brand",      0.15),
    ("vertical",   0.12),
    ("technical",  0.08),
]

# How those weights change with how well known the brand is.
#
# The weights are not cosmetic. In a broad comparison query the model answers
# with the most frequently written-about names, so a brand nobody writes about
# cannot appear there however good its site is. In a narrow query frequency
# stops helping, because almost nobody has written about the narrow thing — so
# whoever has the matching text wins. Measuring a mid-size brand mostly on
# broad comparisons therefore spends the audit on ground it cannot take.
#
# 'brand' rises as the brand gets smaller: for an unknown company the useful
# question is whether the model knows it at all, not where it places. 'problem'
# is flat at 20% everywhere — symptom-shaped queries do not care about size.
#
# Same key order in all three, so the same type always absorbs the rounding.
PROMPT_MIXES: dict[str, list[tuple[str, float]]] = {
    # Broad queries are winnable, so they keep real weight. This is PROMPT_MIX.
    "large": PROMPT_MIX,
    # Mid-size with little or no SEO: the model knows the brand but never
    # recalls it unprompted. Weight moves to the long tail.
    "mid": [
        ("comparison", 0.10),
        ("commercial", 0.15),
        ("problem",    0.20),
        ("brand",      0.15),
        ("vertical",   0.25),
        ("technical",  0.15),
    ],
    # Small or new: broad comparisons are close to unwinnable, so they get the
    # minimum, and the priority is establishing whether the model knows anything.
    "small": [
        ("comparison", 0.05),
        ("commercial", 0.10),
        ("problem",    0.20),
        ("brand",      0.20),
        ("vertical",   0.30),
        ("technical",  0.15),
    ],
}

# An audit that does not say the size gets this. Most brands buying visibility
# measurement are mid-size without SEO, and of the three profiles 'mid' is the
# least wrong in either direction.
DEFAULT_BRAND_SIZE = "mid"


def resolve_mix(size: str | None) -> list[tuple[str, float]]:
    """Pick a mix by size, tolerating whatever the client sends."""
    key = (size or "").strip().lower()
    key = {
        "big": "large", "enterprise": "large", "known": "large", "well-known": "large",
        "medium": "mid", "mid-size": "mid", "midsize": "mid",
        "startup": "small", "new": "small",
        "unknown": DEFAULT_BRAND_SIZE, "": DEFAULT_BRAND_SIZE,
    }.get(key, key)
    return PROMPT_MIXES.get(key, PROMPT_MIXES[DEFAULT_BRAND_SIZE])


# One entry per PROMPT_MIX key — _build_generation_prompt() indexes this
# directly, so a missing key is a KeyError at request time, not at import.
PROMPT_TYPE_GUIDE = {
    "comparison": (
        "Someone who knows the category and is weighing options against each other.\n"
        "Examples: best ai visibility tracking tools / "
        "ai visibility tools compared / "
        "cheapest way to monitor brand mentions in ai"
    ),
    "commercial": (
        "Someone ready to buy, asking about price, plans or how to start.\n"
        "Examples: how much does ai visibility tracking cost / "
        "ai brand monitoring free trial / "
        "is there a cheap ai visibility tool"
    ),
    "problem": (
        "Someone with the symptom who does not know this category of tool exists. "
        "They describe what is wrong, not what to buy.\n"
        "Examples: why does my brand not show up in chatgpt / "
        "how do i know what ai says about my company / "
        "my competitors appear in ai answers and i don't"
    ),
    "brand": (
        "Someone who already names a specific product in this category.\n"
        "Examples: profound alternatives / is otterly worth it / "
        "peec ai vs profound"
    ),
    "vertical": (
        "Someone asking about this category for a specific industry, company size "
        "or role.\n"
        "Examples: ai visibility tracking for ecommerce / "
        "brand monitoring for small agencies / "
        "ai seo tools for saas startups"
    ),
    "technical": (
        "Someone asking how it works or how it fits their stack — integrations, "
        "APIs, data, setup.\n"
        "Examples: ai visibility tool with api / "
        "how to track llm mentions programmatically / "
        "export ai search data to looker"
    ),
}


def split_counts(total: int, size: str | None = None) -> dict:
    """Turn the mix into whole numbers that add up to `total` exactly."""
    mix = resolve_mix(size)
    counts = {}
    assigned = 0
    for i, (name, share) in enumerate(mix):
        if i == len(mix) - 1:
            counts[name] = total - assigned      # last one absorbs the rounding
        else:
            n = max(1, round(total * share)) if total >= len(mix) else 0
            counts[name] = n
            assigned += n
    if counts[mix[-1][0]] < 0:
        counts[mix[-1][0]] = 0
    return counts


def _is_junk_prompt(p: str) -> bool:
    low = p.lower()
    if re.search(r'\b(x vs\.? y|\[.*?\]|<.*?>|tool a|brand a)\b', low):
        return True
    if len(p.split()) > 12 or len(p.split()) < 2:
        return True
    return False


def _build_generation_prompt(brand: str, category: str, counts: dict,
                            competitors: list[str] | None = None,
                            language: str = "English") -> str:
    blocks = []
    for name, n in counts.items():
        if n <= 0:
            continue
        blocks.append(f"{n} of type {name.upper()}:\n{PROMPT_TYPE_GUIDE[name]}")
    rivals = ""
    if competitors:
        # Without the real names the model invents plausible-sounding rivals,
        # and the brand-type prompts end up measuring companies that do not exist.
        rivals = ("Real competitors in this market: " + ", ".join(competitors[:6]) +
                  ". Use these names in BRAND queries, not invented ones.\n\n")
    return (
        f"Category: {category}\n\n"
        + rivals +
        f"Write search queries real people type into ChatGPT about this category.\n\n"
        + "\n\n".join(blocks) +
        "\n\nRules:\n"
        f"- Write every query in {language}. These are the words buyers in this "
        f"market actually type.\n"
        "- 3 to 10 words each. Plain lowercase, how people actually type.\n"
        "- NEVER use placeholders like 'X vs Y' or brackets.\n"
        f"- Do not mention {brand} in any query EXCEPT the BRAND ones - those are "
        f"about {brand} by definition.\n"
        "- Stay inside the stated category, do not drift to adjacent markets.\n\n"
        "Output format, one per line, nothing else. Use the label that matches "
        "the type you were asked for:\n"
        "COMMERCIAL: the query\n"
        "COMPARISON: the query\n"
        "PROBLEM: the query\n"
        "BRAND: the query\n"
        "VERTICAL: the query\n"
        "TECHNICAL: the query"
    )


def _parse_generated(response: str, counts: dict) -> list[dict]:
    """Read the labelled lines back. Unlabelled lines are dropped: they are
    stray prose, not queries the model intended to produce."""
    out = []
    per_type = {k: 0 for k in counts}
    for raw in response.strip().split("\n"):
        line = raw.strip().lstrip("-*\u2022 ").strip()
        if not line:
            continue
        ptype, _, text = line.partition(":")
        ptype = ptype.strip().lower()
        if ptype not in counts:
            continue
        text = text.strip().strip('"\'')
        if not text or _is_junk_prompt(text):
            continue
        if per_type.get(ptype, 0) >= counts.get(ptype, 0):
            continue                              # this bucket is already full
        per_type[ptype] += 1
        out.append({"text": text[0].upper() + text[1:], "type": ptype})
    return out


def _fallback_prompts(category: str, total: int) -> list[dict]:
    """Used when generation returns nothing usable. Spread across types rather
    than collapsing into one, so a failed generation still produces a mix."""
    base = [
        {"text": f"Best {category} tools", "type": "commercial"},
        {"text": f"How much does {category} cost", "type": "commercial"},
        {"text": f"{category} compared", "type": "comparison"},
        {"text": f"Alternatives to leading {category} tools", "type": "comparison"},
        {"text": f"How to choose a {category} tool", "type": "problem"},
        {"text": f"What is {category} and why does it matter", "type": "problem"},
        {"text": f"{category} for small business", "type": "vertical"},
        {"text": f"{category} with open API", "type": "technical"},
    ]
    out = []
    while len(out) < total and base:
        out.extend(base[: total - len(out)])
    return out[:total]


async def generate_prompts(brand: str, category: str,
                           competitors: list[str] | None = None,
                           country: str = "US",
                           language: str = "",
                           brand_size: str = "",
                           count: int | None = None) -> list[dict]:
    # Competitors change the brand-type prompts, so they belong in the key.
    # Market changes both the language and the rivals, so it belongs in the key.
    language = language or market_language(country)
    # Language is in the key as well as country: same market, different audience
    # language means different prompts.
    # Size belongs in the key too. Two brands in the same category at different
    # sizes get different mixes, and without this the first one audited would
    # serve its prompts to the second from cache.
    size_key = (brand_size or DEFAULT_BRAND_SIZE).strip().lower()
    total = wanted_prompt_count(count)
    # The count is in the key. Without it, an audit asking for fifty would be
    # served the twenty a previous audit of the same category generated, and
    # the only symptom would be the number of rows.
    cache_key = "|".join([category.strip().lower(), (country or "US").upper(), language,
                          size_key, str(total),
                          ",".join(sorted(c.lower() for c in (competitors or [])))])
    if cache_key in PROMPT_CACHE:
        print(f"Prompt cache hit: {cache_key}")
        return PROMPT_CACHE[cache_key]

    counts = split_counts(total, brand_size)
    response = await ask_openai(_build_generation_prompt(brand, category, counts, competitors, language))
    prompts = _parse_generated(response, counts)

    if len(prompts) < 2:
        print("  prompt generation produced too little, using fallback")
        prompts = _fallback_prompts(category, total)

    by_type = {}
    for p in prompts:
        by_type[p["type"]] = by_type.get(p["type"], 0) + 1
    print(f"  prompts by type ({size_key}): {by_type}")

    PROMPT_CACHE[cache_key] = prompts
    return prompts
@app.post("/check-brand", dependencies=[Depends(caller)])
async def check_brand(request: dict):
    brand = request.get("brand", "")
    info = await enrich_brand(brand)
    return {"known": info.get("known", False), "category": info.get("category", "")}

AUDIT_CACHE: dict = {}
AUDIT_CACHE_TTL = int(os.getenv("AUDIT_CACHE_TTL", "3600"))

async def discover_brands(results: list[dict], known: list[str], category: str) -> list[str]:
    """Product names the models mentioned that nobody asked us to look for.

    Run once over all answers rather than once per prompt: the extra call costs
    about half a cent, twenty would not be worth it. These are often the more
    useful finding - a rival the client did not know they had.
    """
    blob = "\n\n".join(
        (r["chatgpt"].get("answer") or "")[:1200] for r in results
    )[:14000]
    if not blob.strip():
        return []

    # "Names recommended or compared" was too wide a net. An audit of VR
    # entertainment venues came back with Meta Quest 3 ranked second among the
    # brands taking the client's visibility — a headset the venues buy, not a
    # venue competing with them. The question a buyer is actually choosing
    # between is the one worth asking.
    prompt = (
        f"Below are AI answers to someone asking about: {category}.\n\n"
        "List the named businesses or products a buyer would be choosing "
        "between here. One per line, nothing else.\n"
        "Rules:\n"
        "- Only names that are themselves an answer to that question. Leave out "
        "equipment, platforms and suppliers that the answer mentions as things "
        "those businesses use or sell rather than compete with.\n"
        "- Real names only. Not generic terms like 'CRM' or 'loyalty program'.\n"
        "- Write each name as it appears in the text.\n"
        "- If one of them appears under several names, give the shortest form "
        "that appears in the text.\n"
        "- If there are none, reply NONE.\n\n"
        f"Answers:\n{blob}"
    )
    try:
        raw = await ask_openai(prompt)
    except Exception as exc:
        print(f"  brand discovery failed: {type(exc).__name__}")
        return []

    tracked = [k for k in known if k]
    found: list[str] = []
    for line in (raw or "").split("\n"):
        name = line.strip().lstrip("-*0123456789. ").strip()
        if not name or name.upper() == "NONE" or len(name) > 40:
            continue
        if not _strip_separators(name)[0]:
            continue
        # Already tracked, or already found under a different spelling.
        # Compared with same_brand rather than by exact flattened string: the
        # old test let "BATTLE START Arena" through as a brand nobody had
        # asked about, in an audit of Battle Start.
        if any(same_brand(name, k) for k in tracked):
            continue
        if any(same_brand(name, f) for f in found):
            continue
        found.append(name)
    # The prompt asks for one form per business, but a model asked twice does
    # not answer twice the same, and a run that split ANVIO from ANVIO VR had
    # halved one business's share without anything on screen to show it. Done
    # after the loop rather than inside it because the shorter form can arrive
    # second.
    found = collapse_variants(found, tracked)
    return found[:12]


def share_of_voice(results: list[dict], counted: list[str], clean_brand: str,
                   competitors: list[str]) -> dict:
    """Each brand's share of every naming event in the answers.

    Visibility says how often this brand was named. Share of voice says how much
    of the conversation it held, which is a different question: a brand named in
    half the answers looks strong until the other half named four rivals each.

    The denominator is every brand the models actually named — the tracked list,
    this brand, and the ones discovered in the answers that nobody asked about.
    Dividing by the tracked list alone would be the flattering version: add a
    competitor to the form and everyone's share drops, which would mean the
    number measured our form rather than the market.

    Counted in naming events, not prompts. A brand named by three models for the
    same question held three slots, and the denominator counts the same way.

    Returns `total: 0` when nobody was named at all. The caller must not render
    that as 0% — a share of nothing is undefined, not zero, and the two look
    identical once they reach a screen.
    """
    counts: dict[str, int] = {}

    counts[clean_brand] = sum(1 for r in results for m in counted
                              if r.get(m, {}).get("mentioned"))

    for name in competitors:
        counts[name] = sum(1 for r in results for m in counted
                           if name in (r.get(m, {}).get("competitors_found") or []))

    # Whatever the models brought up unprompted. Absent on a run stored before
    # discovery existed, which simply leaves those brands out rather than
    # breaking the sum.
    seen: list[str] = []
    for r in results:
        for m in counted:
            for name in (r.get(m, {}).get("discovered_brands") or []):
                # Not `name not in counts`: a stored run can carry a discovered
                # name that is this brand under another spelling, and admitting
                # it here would give the brand a second row to compete with.
                if not any(same_brand(name, k) for k in counts) and name not in seen:
                    seen.append(name)

    # Runs stored before discovery collapsed variants still hold both forms, so
    # the split has to be undone here too rather than only at discovery — the
    # chart reads the stored rows, and an old audit reopened is the one place a
    # halved share would still be on screen.
    for name in collapse_variants(seen, [clean_brand] + list(competitors)):
        counts[name] = 0

    for name in list(counts):
        if same_brand(name, clean_brand) or any(same_brand(name, c) for c in competitors):
            continue
        # A row that absorbed "ANVIO VR" has to count the answers that named it
        # that way, or collapsing the two would have thrown the mentions away
        # instead of adding them up.
        counts[name] = sum(
            1 for r in results for m in counted
            if any(d == name or extends_brand(d, name)
                   for d in (r.get(m, {}).get("discovered_brands") or [])))

    total = sum(counts.values())
    rows = [{"name": n,
             "mentions": c,
             "is_your_brand": n == clean_brand,
             "share": round(c / total * 100, 1) if total else None}
            for n, c in counts.items()]
    rows.sort(key=lambda x: (-x["mentions"], x["name"]))

    return {"total": total,
            "yours": rows[0]["share"] if total and rows and rows[0]["is_your_brand"]
                     else next((r["share"] for r in rows if r["is_your_brand"]), None),
            "brands": rows}


def cluster_stats(results: list[dict], counted: list[str]) -> list[dict]:
    """Demand and visibility, side by side, per intent cluster.

    The question this answers is the one neither number answers alone: where is
    there real demand that we are invisible for. A cluster with heavy demand and
    a high mention rate needs defending, not work; a cluster with no demand is
    not worth winning however badly we lose it.

    `prompt_type` is the cluster. It is already assigned to every prompt, and on
    a twenty-prompt audit it is the right grain — clustering twenty phrases by
    their words would produce groups of two, which is noise with a label on it.

    Two separate coverages live here and must never be collapsed into one word:

      - `with_volume` is how many prompts Google had a figure for. Volume is
        only asked for phrases inside the API's 10-word / 80-character limits,
        so this is usually a fraction of the cluster.
      - `mention_rate` is how often the brand was named, over answers received.

    This is why the sum is reported next to the average rather than instead of
    it. A sum scales with how many prompts happened to fit the length limit, so
    a cluster of short comparison queries outranks a cluster of long problem
    queries on eligibility alone. The average does not move with that, which is
    what makes the two clusters comparable at all.
    """
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_type[r.get("prompt_type") or "other"].append(r)

    out = []
    for name, rows in by_type.items():
        # Same denominator rule as the headline score: answers received, never
        # prompts times models asked.
        answers = sum(1 for r in rows for m in counted
                      if (r.get(m, {}).get("answer") or "").strip())
        named = sum(1 for r in rows for m in counted
                    if r.get(m, {}).get("mentioned"))
        mention_rate = round(named / answers * 100, 1) if answers else None

        # Deduplicated by phrase, not by prompt. Two prompts in a cluster often
        # derive the same search phrase — "increase retail customers" can serve
        # three different questions — and counting it once per prompt would sell
        # the same demand three times. The figure has to describe searches, not
        # rows on our screen.
        by_phrase: dict[str, int] = {}
        for r in rows:
            v = r.get("search_volume")
            if isinstance(v, int):
                by_phrase[r.get("keyword_phrase") or r.get("prompt", "")] = v
        vols = list(by_phrase.values())
        avg = round(sum(vols) / len(vols)) if vols else None

        # Average monthly demand in this cluster that the brand is currently not
        # named for. Stated as one sentence on purpose: a figure nobody can
        # explain in a sentence is a figure nobody should sort by.
        #
        # It inherits the volume coverage above — with two prompts out of eight
        # carrying a number, this describes those two. The UI has to show the
        # coverage next to it, which is why both are returned.
        missed = (round(avg * (1 - mention_rate / 100))
                  if avg is not None and mention_rate is not None else None)

        out.append({
            "cluster": name,
            "prompts": len(rows),
            "answers": answers,
            "named": named,
            "mention_rate": mention_rate,
            # Two different counts, because they answer two different questions
            # and one name for both would be a lie in one of them.
            #   with_volume    — prompts that got a figure, which is the
            #                    coverage the screen has to confess to
            #   unique_phrases — distinct search phrases behind those figures,
            #                    which is what the sum and the average are over
            "with_volume": sum(1 for r in rows
                               if isinstance(r.get("search_volume"), int)),
            "unique_phrases": len(vols),
            "search_volume_avg": avg,
            "search_volume_total": sum(vols) if vols else None,
            "missed_demand": missed,
        })

    # Clusters without a single volume figure sort last rather than as zero:
    # unknown demand is not absent demand.
    out.sort(key=lambda c: (c["missed_demand"] is None, -(c["missed_demand"] or 0)))
    return out


def aggregate_audit(results: list[dict], running: list[str], brand: str,
                    clean_brand: str, competitors: list[str],
                    competitor_domains: dict, brand_domain: str) -> dict:
    """Every number the dashboard shows, derived from the results alone.

    Extracted so an audit and an extended audit cannot drift apart. It reads
    only fields that also reach the client, which is what makes recomputing a
    merged set possible at all: the raw answers are discarded before the
    response is sent, so a count that re-scans them could never be reproduced.

    Counting a competitor from `competitors_found` instead of re-scanning the
    raw answer gives identical numbers — process_model already did that scan,
    and this just stops repeating it.
    """
    # Every count below runs over the models that actually answered. It used to
    # run over the literal pair ("gemini", "chatgpt"), which meant a third model
    # could be added, could answer, could name the brand — and appear in none of
    # the numbers. The registry promises that adding a model takes four edits;
    # this is what has to be true for that promise to hold.
    # Copilot is excluded here and scored on its own below. Doing it at this
    # one line is deliberate: visibility, competitor ranking, share of voice
    # and the citation counts all read `counted`, so none of them can pick up
    # a model that was asked a different question.
    counted = [m for m in running if m in ALL_MODELS and m not in SEPARATE_SCORE]
    per_model = {m: sum(1 for r in results if r.get(m, {}).get("mentioned"))
                 for m in ALL_MODELS}
    named_count = sum(per_model[m] for m in counted)

    # Divide by answers, not by attempts.
    #
    # This used to be len(results) * len(running) — every prompt times every
    # model asked. A model that was selected and then failed returns an empty
    # answer for each prompt, and those empties were counted as measurements:
    # "the model did not name you" where the truth is "the model never spoke".
    # One model failing out of three took a third off the score, and off every
    # competitor's rate, without anything on screen saying the figure had moved
    # for that reason. The same mistake as dividing by the models that exist
    # rather than the models that ran, one level further in.
    # Over every model that ran, including the separately scored ones: these
    # two report what each model did, and the banner, the tabs and the retry
    # button all read them. Leaving Copilot out here would have hidden the one
    # fact it currently has to offer — that Bing drew nothing — behind a pair
    # of zeros.
    reported = [m for m in running if m in ALL_MODELS]
    answers_by_model = {
        m: sum(1 for r in results if (r.get(m, {}).get("answer") or "").strip())
        for m in reported
    }
    answered_models = [m for m in reported if answers_by_model[m]]
    # The denominator, however, is only the models answering the same question.
    total_checks = sum(answers_by_model[m] for m in counted)
    visibility_score = (int(named_count / total_checks * 100)
                        if total_checks > 0 else 0)

    mentions_with_link_count = sum(1 for r in results for m in counted
                                   if r.get(m, {}).get("mentioned_with_link"))
    mentions_without_link_count = sum(1 for r in results for m in counted
                                      if r.get(m, {}).get("mentioned_without_link"))

    def get_search_name(b):
        return extract_brand_from_url(b) if b.startswith("http") else b

    competitor_stats = []
    for b in [clean_brand] + competitors:
        search_b = get_search_name(b)
        is_you = b == brand or b == clean_brand
        if is_you:
            by_model = dict(per_model)
            with_link = mentions_with_link_count
            without_link = mentions_without_link_count
        else:
            by_model = {m: sum(1 for r in results
                               if search_b in r.get(m, {}).get("competitors_found", []))
                        for m in ALL_MODELS}
            with_link = sum(1 for r in results for m in counted
                            if search_b in r.get(m, {}).get("competitors_with_link", []))
            without_link = sum(1 for r in results for m in counted
                               if search_b in r.get(m, {}).get("competitors_without_link", []))
        total = sum(by_model[m] for m in counted)
        competitor_stats.append({
            "name": search_b,
            "is_your_brand": is_you,
            # Carried through so the page check can compare this brand's page
            # with the pages of the rivals that actually get named.
            "domain": (brand_domain if is_you else competitor_domains.get(search_b, "")),
            # The named fields stay for stored runs and the existing dashboard;
            # mentions_by_model is the one that grows with the registry.
            "gemini_mentions": by_model.get("gemini", 0),
            "chatgpt_mentions": by_model.get("chatgpt", 0),
            "mentions_by_model": by_model,
            "total_mentions": total,
            "mention_rate": round(total / total_checks * 100, 1) if total_checks > 0 else 0,
            "mentions_with_link": with_link,
            "mentions_without_link": without_link,
        })
    competitor_stats.sort(key=lambda x: x["total_mentions"], reverse=True)
    for i, stat in enumerate(competitor_stats):
        stat["rank"] = i + 1

    return {
        "visibility_score": visibility_score,
        # Two models have a named field each because stored runs and the
        # Supabase columns carry them. Everything beyond the pair lives in
        # model_scores, which is what a new model gets for free.
        "gemini_score": per_model.get("gemini", 0),
        "chatgpt_score": per_model.get("chatgpt", 0),
        "model_scores": {m: per_model[m] for m in counted},
        # The denominator itself, so the dashboard shows the figure this score
        # was computed from rather than recomputing it from prompts × models and
        # disagreeing whenever a model was asked and did not answer.
        "answers": total_checks,
        "models_answered": answered_models,
        # Per model, so whether one spoke is a count of what came back rather
        # than an inference from whichever prompt happened to fail last.
        "answers_by_model": answers_by_model,
        # Of the prompts with no answer, the ones where there was nothing to
        # answer with. Subtracting these from the silence leaves the part that
        # is actually a gap — and it is the only part worth retrying, or
        # apologising for.
        "absent_by_model": {
            m: sum(1 for r in results if (r.get(m) or {}).get("absent"))
            for m in reported
        },
        # Models asked a different question, each with its own score and its
        # own denominator. Kept out of `visibility_score` on purpose; see
        # SEPARATE_SCORE. A reader gets two honest numbers instead of one
        # blended one.
        "separate_scores": {
            m: {"named": per_model.get(m, 0),
                "answers": answers_by_model.get(m, 0),
                "asked": len(results),
                "absent": sum(1 for r in results if (r.get(m) or {}).get("absent")),
                "score": (int(per_model.get(m, 0) / answers_by_model[m] * 100)
                          if answers_by_model.get(m) else 0)}
            for m in reported if m in SEPARATE_SCORE
        },
        "total_prompts": len(results),
        "mentions_score": mentions_with_link_count,
        "citations_score": mentions_without_link_count,
        "competitor_ranking": competitor_stats,
        # Where demand and invisibility overlap. Computed here rather than on
        # screen so an extended audit and a fresh one cannot disagree about it,
        # for the same reason everything else in this function lives here.
        "clusters": cluster_stats(results, counted),
        "share_of_voice": share_of_voice(results, counted, clean_brand, competitors),
    }


@app.post("/audit")
async def run_audit(request: AuditRequest, who: Caller | None = Depends(within_quota)):
    # Before anything resolves a country to a place. Cached, so this is free
    # on every run but the first of the day; skipping it would let a cold
    # start answer the first audit of the morning from the built-in table.
    await load_markets()
    brand = request.brand
    # Both shapes collapse to: a list of names, plus domains where we know them.
    if request.competitor_list:
        competitors = []
        competitor_domains = {}
        for c in request.competitor_list:
            # People paste a comma-separated list into one field out of habit.
            # Left as-is it becomes a single "brand" that appears in no answer,
            # and every competitor silently scores zero.
            names = [n.strip() for n in c.name.split(",") if n.strip()]
            sites = [w.strip() for w in c.website.split(",") if w.strip()]
            for i, n in enumerate(names):
                competitors.append(n)
                site = sites[i] if i < len(sites) else (sites[0] if len(sites) == 1 and len(names) == 1 else "")
                if site:
                    competitor_domains[n] = extract_domain(
                        site if site.startswith("http") else "https://" + site)
    else:
        competitors = [n.strip() for c in request.competitors
                       for n in c.split(",") if n.strip()]
        competitor_domains = {}
    description = request.description
    website = request.website.strip()

    # Named once, because it is now read in three places and two of them were
    # written as though it already existed. It did not: every audit, in every
    # market, raised NameError on the line below and returned a 500 that the
    # interface showed as "Something went wrong."
    country = (request.country or "US").upper()

    cache_key = "|".join([brand.strip().lower(),
                          ",".join(sorted(c.lower() for c in competitors)),
                          website.lower(), country,
                          (request.language or ""),
                          # Size changes which prompts run, so the same brand at
                          # two sizes is two different audits.
                          (request.brand_size or "").strip().lower(),
                          # Two audits of the same brand on different models are
                          # different audits, not a cache hit.
                          # With the market, because the market now decides
                          # which models run: the same brand in two countries
                          # is measured by two different sets of engines, and
                          # a key blind to that would serve one country's run
                          # as the other's.
                          ",".join(sorted(selected_models(request.models, country))),
                          "|".join(sorted(p.strip() for p in request.custom_prompts)),
                          "|".join(sorted(p.strip() for p in request.extra_prompts))])
    cached = AUDIT_CACHE.get(cache_key)
    if cached and (asyncio.get_event_loop().time() - cached[0]) < AUDIT_CACHE_TTL:
        print(f"Audit cache hit: {cache_key}")
        return {**cached[1], "from_cache": True}

    MODEL_ERRORS.clear()
    MODEL_ABSENT.clear()
    MODEL_FAILURES.clear()
    MODEL_OFF_MARKET.clear()
    YANDEX_QUERIES.clear()

    brand_info = await enrich_brand(brand, description, website)
    # An undetermined category should not silently become "<brand> category":
    # prompts built on a made-up market measure nothing.
    category = brand_info.get("category") or "Unknown"
    clean_brand = brand_info.get("clean_brand", brand)
    language = (request.language or "").strip() or market_language(request.country)

    sent = [p.strip() for p in request.custom_prompts if p.strip()]
    custom = sent[:MAX_CUSTOM_PROMPTS]
    if len(sent) > len(custom):
        # Said out loud rather than done quietly. A list silently shortened is
        # a smaller audit wearing the size that was asked for, and the only
        # trace used to be a row count in an export.
        print(f"  WARNING: {len(sent)} prompts sent, measuring {len(custom)}"
              f" (MAX_CUSTOM_PROMPTS={MAX_CUSTOM_PROMPTS})")
    extra = [p.strip() for p in request.extra_prompts if p.strip()][:MAX_EXTRA_PROMPTS]
    if custom:
        # Hand-written prompts replace generation entirely. The point of choosing
        # "manual" is to measure exactly these, so quietly topping them up with
        # generated ones would defeat it.
        print(f"  using {len(custom)} custom prompt(s), generation skipped")
        prompt_specs = [{"text": p, "type": "custom"} for p in custom]
    else:
        prompt_specs = await generate_prompts(clean_brand, category, competitors,
                                              request.country, language,
                                              request.brand_size,
                                              request.prompt_count)
    # Added prompts sit on top of whatever the branch above produced, in both
    # modes. A tracked query is watched ALONGSIDE the rest; replacing the whole
    # set with it was the old behaviour and it silently changed what the
    # visibility score was a percentage of.
    if extra:
        seen = {p["text"].strip().lower() for p in prompt_specs}
        added = 0
        for text in extra:
            if text.lower() in seen:
                continue          # already being measured; running it twice costs twice
            seen.add(text.lower())
            prompt_specs.append({"text": text, "type": "tracked"})
            added += 1
        print(f"  plus {added} tracked prompt(s), {len(prompt_specs)} in total")

    prompts = [p["text"] for p in prompt_specs]
    prompt_type_by_text = {p["text"]: p["type"] for p in prompt_specs}

    # Figure out the brand's own domain if we can — this is what lets us tell
    # "mentioned with a link to your site" (mention) apart from "named with no
    # link" (citation). Prefer an explicit website; fall back to the brand
    # input if it was a URL; otherwise we simply won't have a reliable domain
    # and mentions_with_link will be 0 for this brand until one is provided.
    if website:
        brand_domain = extract_domain(website if website.startswith('http') else 'https://' + website)
    elif brand.startswith('http'):
        brand_domain = extract_domain(brand)
    else:
        brand_domain = ""

    running = selected_models(request.models, country)
    print(f"  models for this run: {', '.join(running)}")
    if MODEL_OFF_MARKET:
        print(f"  not measured in {country}: {', '.join(sorted(MODEL_OFF_MARKET))}")

    async def _skip() -> str:
        """A model that was not selected returns nothing and costs nothing."""
        return ""

    async def run_prompt(prompt, phrases: dict[str, str]):
        """Every registered model, asked in parallel, keyed by name.

        Was a two-element gather naming gemini and chatgpt. A model added to the
        registry was then selected and counted but never actually asked, which
        would have scored it as a silent zero for every prompt.

        Not every model gets the same text. Copilot is asked the search phrase
        behind the prompt rather than the prompt; see SEPARATE_SCORE.
        """
        answers = await asyncio.gather(*[
            ASK[m](query_for(m, prompt, phrases), request.country)
            if m in running else _skip()
            for m in ALL_MODELS
        ])
        return prompt, dict(zip(ALL_MODELS, answers))

    async def demand() -> tuple[dict, dict]:
        """Derive searchable phrases, then price the whole set in one request.

        Two steps, one after the other, but the pair still runs alongside the
        answers — and the answers take far longer, so this costs no wall time.

        Prompts with no derived phrase are asked about as themselves. That is
        rarely useful, but it is the difference between an empty column and a
        column with a few exact matches in it, and the row says which it got.
        """
        if not KEYWORD_VOLUME_ENABLED:
            return {}
        phrases = sorted({p for ps in derived.values() for p in ps})
        fallback = [p.strip().lower() for p in prompts if p not in derived]
        return await keyword_volumes(phrases + fallback, request.country)

    # Deriving the phrases now rather than alongside the answers, because
    # Copilot is asked one. It is a single call and the answers take minutes,
    # so the wait is noise; pricing them stays parallel, where the time is.
    derived: dict[str, list[str]] = {}
    if KEYWORD_VOLUME_ENABLED or COPILOT_ENABLED:
        try:
            derived = await prompt_keywords(prompts, request.language)
        except Exception as exc:
            print(f"  keyword derivation failed: {type(exc).__name__}")

    # One phrase per prompt for the models that want a phrase. The first the
    # model offered: the busiest phrase would be the better choice, but volumes
    # are not priced yet and waiting for them would serialise the whole audit
    # behind DataForSEO.
    search_phrase = {p: (derived.get(p) or [""])[0] for p in prompts}
    search_phrase = {p: v for p, v in search_phrase.items() if v}

    # The volume work does not depend on the answers, so it runs alongside them
    # rather than adding to the wait.
    prompt_results, volumes = await asyncio.gather(
        asyncio.gather(*[run_prompt(p, search_phrase) for p in prompts]),
        demand(),
    )

    results = []
    all_urls = {}
    sample_quote = ""

    # Resolved once for the whole audit, before anything reads a URL. A link
    # four models cited costs one request this way rather than four, and the
    # work happens before any matching so nothing downstream has to know that
    # a wrapper was ever involved.
    redirect_map = await resolve_redirects({
        u for _, answers in prompt_results
        for a in (answers or {}).values()
        for u in extract_urls(a or "")
    })

    def process_model(prompt, answer, competitors):
        nonlocal all_urls
        answer_lower = answer.lower()
        name_mentioned = brand_in_text(answer, clean_brand)

        # Cleaned here, at the top, so everything below matches against a real
        # page. A competitor's own link behind a Google wrapper matches no
        # domain at all, and the answer would be filed as naming them without
        # linking to them — a wrong verdict from a URL nobody could read.
        urls = [clean_source_url(redirect_map.get(u, u)) for u in extract_urls(answer)]
        urls = [u for u in urls
                if u and not is_search_page(u) and not is_not_a_page(u)]

        has_own_link = any(url_matches_name(u, brand_domain, clean_brand) for u in urls)

        competitors_with_link = []
        competitors_without_link = []
        for c in competitors:
            if not brand_in_text(answer, c):
                continue
            # A known domain is an exact test; without one we fall back to
            # matching the name against the domain, which is a guess.
            if any(url_matches_name(u, competitor_domains.get(c, ""), c) for u in urls):
                competitors_with_link.append(c)
            else:
                competitors_without_link.append(c)

        # Per page, not per site.
        #
        # This kept one record per domain and the first URL that reached it, so
        # "reddit.com, cited 12 times" carried a single thread and the other
        # eleven pages were gone. For a score that is enough — a citation is a
        # citation. For deciding where to go and get mentioned it is not: the
        # site is not the place, the page is.
        #
        # Already cleaned above — wrappers resolved, tracking stripped, search
        # pages dropped — so this only has to remove the repeats.
        cited = []
        for page in urls:
            if page not in cited:
                cited.append(page)
            rec = all_urls.get(page)
            if rec is not None:
                # Which questions sent a model here, not just the first one.
                # A page cited for one prompt out of ten and a page cited for
                # six are different propositions, and "prompt" — singular, set
                # on first sight — could not tell them apart.
                if prompt not in rec["prompts"]:
                    rec["prompts"].append(prompt)
            else:
                all_urls[page] = {"url": page, "domain": extract_domain(page),
                                  "total": 0, "prompt": prompt,
                                  "prompts": [prompt],
                                  # A counter per registered model. The two
                                  # named ones are read by the stored-citation
                                  # merge in /audit/extend, so they keep their
                                  # keys whether or not those models ran.
                                  **{f"{m}_count": 0 for m in ALL_MODELS}}

        return {
            "name_mentioned": name_mentioned,
            "has_own_link": has_own_link,
            "urls": urls,
            # Deduplicated, because the counters downstream are counting
            # answers that cite a page, not times the string appears. Gemini
            # and OpenAI have their sources appended to the answer text, so a
            # page named in the body and again in that list was being counted
            # twice — not an edge case but the ordinary path, quietly doubling
            # the better-behaved models' citations against everyone else's.
            "cited": cited,
            "competitors_with_link": competitors_with_link,
            "competitors_without_link": competitors_without_link,
        }

    for prompt, answers in prompt_results:
        # One block per registered model, built the same way for all of them.
        # This used to be two hand-written blocks, which is why a third model
        # could be asked a question and still appear nowhere in the output.
        row: dict = {
            "prompt": prompt,
            "prompt_type": prompt_type_by_text.get(prompt, "comparison"),
        }
        # What Copilot was actually typed, when that was not the prompt. On
        # screen beside its answer, because a result shown under a question it
        # was not asked is the kind of small lie this whole audit is against.
        if search_phrase.get(prompt):
            row["search_query"] = search_phrase[prompt]
        # The sub-questions Yandex broke this prompt into. Kept on the row
        # rather than aggregated away: they are specific to the question, and
        # a list of sub-questions detached from the question it came from is
        # just a word cloud.
        if YANDEX_QUERIES.get(prompt):
            row["sub_queries"] = YANDEX_QUERIES[prompt]
        # Absent when there was no phrase to ask about or Google has no data for
        # it. Absent, not zero: zero would claim nobody searches it.
        #
        # The derived phrase is preferred over the prompt because the prompt is
        # a sentence and the phrase is what people type. When several phrases
        # came back, the busiest one wins — the question is whether there is
        # demand behind this prompt, and the best phrase answers it.
        best = None
        for phrase in derived.get(prompt, []):
            v = volumes.get(phrase)
            if v and isinstance(v.get("search_volume"), int):
                if best is None or v["search_volume"] > best[1]:
                    best = (phrase, v["search_volume"])
        if best:
            row["search_volume"] = best[1]
            row["keyword_phrase"] = best[0]
            # Says this number belongs to a rewrite, not to the prompt. Without
            # it the screen would read as "this many people typed this prompt",
            # which is false for every row here.
            row["keyword_source"] = "derived"
        else:
            vol = volumes.get(prompt.strip().lower())
            if vol and isinstance(vol.get("search_volume"), int):
                row["search_volume"] = vol["search_volume"]
                row["keyword_phrase"] = prompt.strip().lower()
                row["keyword_source"] = "exact"   # the prompt itself
        for m in ALL_MODELS:
            answer = answers.get(m, "")
            facts = process_model(prompt, answer, competitors)

            # One increment per answer that cites the page, which is what the
            # number is read as everywhere it is shown.
            for page in facts["cited"]:
                all_urls[page][f"{m}_count"] += 1
                all_urls[page]["total"] += 1

            mentioned = facts["name_mentioned"]
            with_link = mentioned and facts["has_own_link"]
            if not sample_quote and mentioned:
                sample_quote = find_mention_sentence(answer, clean_brand) or sample_quote

            row[f"_{m}_raw"] = answer
            row[m] = {
                "mentioned": mentioned,
                "mentioned_with_link": with_link,
                "mentioned_without_link": mentioned and not with_link,
                "competitors_found": list(set(facts["competitors_with_link"]
                                              + facts["competitors_without_link"])),
                "competitors_with_link": facts["competitors_with_link"],
                "competitors_without_link": facts["competitors_without_link"],
                "answer": trim_answer(answer),
                # The cleaned list, not a second parse of the answer text.
                #
                # This read split_sources(answer) and so walked straight past
                # the resolving and de-duplicating done at the top of
                # process_model: under a Gemini answer it printed nine
                # vertexaisearch.cloud.google.com/grounding-api-redirect links,
                # which name nothing and lead nowhere a reader would recognise.
                #
                # Taking facts["cited"] also means the list under an answer and
                # the citation counts are the same set of pages. Two parses of
                # the same text are two chances to disagree.
                "sources": facts["cited"][:12],
                "cited_domains": unique_domains(facts["urls"]),
            }
            # Set only where it is true, so a row from an older run reads the
            # same as one from today: absent is a claim, and its absence is
            # not the opposite claim.
            if prompt in MODEL_ABSENT.get(m, ()):
                row[m]["absent"] = True
        results.append(row)

    # Discovery runs before aggregation because share of voice divides by every
    # brand the models named, and a brand nobody thought to track is still a
    # brand that took the slot. Dividing by the tracked list alone would flatter
    # everyone in it, this brand included.
    discovered = await discover_brands(results, competitors + [clean_brand], category)
    if discovered:
        print(f"  discovered {len(discovered)} brand(s) nobody asked about: {', '.join(discovered)}")
        for r in results:
            for model_key in ALL_MODELS:
                answer = r[model_key].get("answer") or ""
                r[model_key]["discovered_brands"] = [
                    d for d in discovered if brand_in_text(answer, d)
                ]
    else:
        for r in results:
            for model_key in ALL_MODELS:
                r[model_key]["discovered_brands"] = []

    totals = aggregate_audit(results, running, brand, clean_brand, competitors,
                             competitor_domains, brand_domain)
    answered_by = totals["answers_by_model"]
    absent_by = totals["absent_by_model"]
    gemini_mentions = totals["gemini_score"]
    openai_mentions = totals["chatgpt_score"]
    visibility_score = totals["visibility_score"]
    answers_count = totals["answers"]
    mentions_with_link_count = totals["mentions_score"]
    mentions_without_link_count = totals["citations_score"]
    competitor_stats = totals["competitor_ranking"]


    citations = sorted(all_urls.values(), key=lambda x: x["total"], reverse=True)[:MAX_CITED_PAGES]
    summary = "Brand: " + clean_brand + ", Category: " + category + ", Score: " + str(visibility_score) + "%"

    rec_response = "" if request.skip_recommendations else await ask_openai(
        "You are an AI visibility consultant. Give exactly 3 specific recommendations to improve " + clean_brand + " visibility in AI models. Category: " + category + """ Format each as:
PRIORITY: [High/Medium/Low]
ACTION: [specific action]
WHY: [one sentence]
EFFORT: [Easy/Medium/Hard]
Data: """ + summary)

    # Raw answers are working data: they are large, and the payload is stored.
    # Driven by the registry so a new model's raw text cannot be left behind.
    for r in results:
        for m in ALL_MODELS:
            r.pop(f"_{m}_raw", None)

    payload = {
        "brand": clean_brand,
        "category": category,
        "brand_domain": brand_domain,
        "category_source": brand_info.get("category_source", ""),
        "needs_description": brand_info.get("needs_description", False),
        "site_issue": brand_info.get("site_issue", ""),
        "country": (request.country or "US").upper(),
        "language": language,
        "run_at": datetime.now(timezone.utc).isoformat(),
        # Which exact model answered, so two runs made with different versions
        # are not read as comparable. Registry-driven for the same reason as
        # everything else here.
        "models_used": {m: MODEL_VERSIONS[m]() for m in ALL_MODELS},
        "keyword_volume": {
            "enabled": KEYWORD_VOLUME_ENABLED,
            "with_data": sum(1 for r in results if r.get("search_volume") is not None),
            "eligible": sum(1 for p in prompts if keyword_eligible(p)),
            "total": len(prompts),
        },
        "models_run": running,
        # What was asked, and what actually came back. A model can be in the
        # first list and absent from the second: selected, called, and silent.
        "models_answered": totals["models_answered"],
        # The raw counts as well as the per-model blocks below that reshape
        # them. The guard at the end of this function was already logging these
        # two as dropped: they reach the screen only inside model_status, and
        # anything reading the stored payload for its own purposes — the link
        # work above, a later report — should not have to take them apart.
        "answers_by_model": totals["answers_by_model"],
        "absent_by_model": totals["absent_by_model"],
        "models_available": available_models(),
        # Built from the registry, so a model added later reports its status
        # without this block being touched. "did not run" and "ran and found
        # nothing" are different facts and must not look alike.
        #
        # `ok` counts answers instead of reading MODEL_ERRORS. That dict holds
        # one string per model and every prompt overwrites it, so the verdict
        # came from whichever prompt happened to go last: a model that answered
        # nine and failed the tenth was reported silent, and one that failed
        # nine and scraped through on the last was reported fine. The score
        # underneath was always right — it divides by answers received — so the
        # figure and the sentence above it could disagree.
        #
        # `answered` and `asked` are published so a partial run can say how
        # partial instead of rounding to all or nothing.
        "model_status": {
            m: {"ok": answered_by.get(m, 0) > 0,
                "enabled": MODEL_SWITCHES[m](),
                "selected": m in running,
                "answered": answered_by.get(m, 0),
                "asked": len(results) if m in running else 0,
                # Of the unanswered, how many had nothing there to answer.
                "absent": absent_by.get(m, 0),
                "error": model_error(m, m in running)}
            for m in ALL_MODELS
        },
        "visibility_score": visibility_score,
        "answers": answers_count,
        "model_scores": totals["model_scores"],
        # Demand against visibility per cluster. It was computed and then left
        # behind here for a day: aggregate_audit produced it, this dict names
        # its fields one by one, and a field nobody names is a field nobody
        # sends. The guard below exists so the next one cannot do that quietly.
        "clusters": totals["clusters"],
        "share_of_voice": totals["share_of_voice"],
        # Computed since Copilot was first scored apart, and dropped from the
        # response on every run since. The warning below has been printing
        # `dropping aggregate fields: ['separate_scores']` into the log the
        # whole time — a number measured, scored and never shown, which is the
        # exact fault that warning was written to catch. It caught it. Nobody
        # was reading the log.
        "separate_scores": totals["separate_scores"],
        "gemini_score": gemini_mentions,
        "chatgpt_score": openai_mentions,
        "total_prompts": len(prompts),
        "mentions_score": mentions_with_link_count,
        "citations_score": mentions_without_link_count,
        "results": results,
        "competitor_ranking": competitor_stats,
        "citations": citations,
        "discovered_brands": discovered,
        "sample_quote": sample_quote,
        "recommendations": rec_response,
        "debug": {
            "category": category,
            "clean_brand": clean_brand,
            "prompts_generated": len(prompts),
            "prompts": prompts,
            "competitors_in": competitors,
            "answer_lengths": [len(r["chatgpt"].get("answer") or "") for r in results],
            "model_errors": dict(MODEL_ERRORS),
        },
    }

    # Everything aggregate_audit computed has to leave the building. This dict
    # lists its fields by hand, so adding one to the aggregate and forgetting it
    # here produces a feature that is computed, stored, tested green and never
    # seen — which is exactly what happened to `clusters`.
    #
    # A log rather than an exception: a missing field should not take the audit
    # down, and Railway's log is where the last two of these were caught.
    dropped = [k for k in totals if k not in payload]
    if dropped:
        print(f"WARNING: audit response is dropping aggregate fields: {dropped}")

    got_answers = any(r[m].get("answer") for r in results for m in running)
    if "chatgpt" not in MODEL_ERRORS and got_answers:
        AUDIT_CACHE[cache_key] = (asyncio.get_event_loop().time(), payload)

    return payload

# ─────────────────────────────────────────────────────────────
# Extending an audit: measure a few more prompts and fold them in
# ─────────────────────────────────────────────────────────────

def merge_citation(cur: dict, c: dict) -> None:
    """Fold one citation record into another for the same page.

    Counters add, prompts union.

    Written once because the two callers had already drifted. The extend path
    summed "gemini_count" and "chatgpt_count" by name and dropped the other
    three models' citations on every merge — which is what a hand-written list
    of two does the first time a third model exists, quietly and only on the
    path that merges.
    """
    for k in [f"{m}_count" for m in ALL_MODELS] + ["total"]:
        if k in c:
            cur[k] = cur.get(k, 0) + c.get(k, 0)
    seen = cur.setdefault("prompts", [])
    # Records stored before prompts was a list carry the single "prompt" it
    # replaced, so an audit extended today does not lose what it knew.
    incoming = c.get("prompts") or ([c["prompt"]] if c.get("prompt") else [])
    for p in incoming:
        if p not in seen:
            seen.append(p)


class ExtendRequest(AuditRequest):
    """An audit already seen, plus the prompts to add to it.

    previous_results are the result rows the caller already holds, exactly as
    /audit returned them. They are not re-measured and not re-charged.
    """
    previous_results: list[dict] = []
    previous_citations: list[dict] = []


@app.post("/audit/extend", dependencies=[Depends(caller)])
async def extend_audit(request: ExtendRequest):
    new_prompts = [p.strip() for p in request.extra_prompts if p.strip()][:MAX_EXTRA_PROMPTS]
    previous = request.previous_results or []

    if not new_prompts:
        return {"error": "no prompts to add"}
    if not previous:
        return {"error": "nothing to extend",
                "detail": "Send the results you already have, or run a normal audit."}

    # Skip anything already measured. Adding a prompt twice would charge twice
    # and weight it double in the score.
    seen = {r.get("prompt", "").strip().lower() for r in previous}
    todo = [p for p in new_prompts if p.lower() not in seen]
    if not todo:
        return {"error": "those prompts are already in this audit"}

    # Measure ONLY the added prompts, through the ordinary audit path so that a
    # prompt measured here is measured exactly as one measured there.
    sub = AuditRequest(**{**request.model_dump(
        exclude={"previous_results", "previous_citations", "extra_prompts", "custom_prompts"}),
        "custom_prompts": todo, "extra_prompts": [], "skip_recommendations": True})
    measured = await run_audit(sub)
    if not isinstance(measured, dict) or "results" not in measured:
        return {"error": "could not measure the added prompts", "detail": str(measured)[:300]}

    merged = previous + measured["results"]

    # The same function the ordinary audit uses, so an extended audit and a
    # fresh one of the same prompts cannot report different numbers.
    running = measured.get("models_run") or selected_models(request.models, request.country)
    competitors, competitor_domains = [], {}
    for c in request.competitor_list:
        for i, n in enumerate([x.strip() for x in c.name.split(",") if x.strip()]):
            competitors.append(n)
            sites = [w.strip() for w in c.website.split(",") if w.strip()]
            site = sites[i] if i < len(sites) else (sites[0] if len(sites) == 1 else "")
            if site:
                competitor_domains[n] = extract_domain(
                    site if site.startswith("http") else "https://" + site)
    if not competitors:
        competitors = [n.strip() for c in request.competitors for n in c.split(",") if n.strip()]

    clean_brand = measured.get("brand") or request.brand
    brand_domain = measured.get("brand_domain", "")
    totals = aggregate_audit(merged, running, request.brand, clean_brand,
                             competitors, competitor_domains, brand_domain)

    # Citation counts add up by domain; the list stays capped the same way.
    # Keyed by page, because a record is a page now. Keying by domain would
    # fold every page of a site into whichever one arrived first — the exact
    # collapse this change exists to undo.
    by_page = {c["url"]: dict(c) for c in (request.previous_citations or [])}
    for c in measured.get("citations", []):
        cur = by_page.get(c["url"])
        if cur:
            merge_citation(cur, c)
        else:
            by_page[c["url"]] = dict(c)
    citations = sorted(by_page.values(), key=lambda x: x.get("total", 0), reverse=True)[:MAX_CITED_PAGES]

    print(f"  extended audit: {len(previous)} + {len(measured['results'])} = {len(merged)} prompts")

    return {**measured, **totals,
            "results": merged,
            "citations": citations,
            "added_prompts": todo,
            # The caller keeps its own recommendations: these were not regenerated.
            "recommendations": "",
            "extended_at": datetime.now(timezone.utc).isoformat()}


class AddModelsRequest(AuditRequest):
    """A finished audit, plus the models to fill in on the prompts it already has.

    The mirror of /audit/extend. That one holds the models still and adds
    prompts; this one holds the prompts still and adds models. Both exist
    because a run can come up short in either direction, and re-running from
    scratch to recover one of them pays again for everything that worked.
    """
    previous_results: list[dict] = []
    previous_citations: list[dict] = []
    add_models: list[str] = []


@app.post("/audit/add-models", dependencies=[Depends(caller)])
async def add_models_to_audit(request: AddModelsRequest):
    previous = request.previous_results or []
    if not previous:
        return {"error": "nothing to add to",
                "detail": "Send the results you already have, or run a normal audit."}

    wanted = [m for m in request.add_models if m in ALL_MODELS]
    if not wanted:
        return {"error": "no known model to add",
                "detail": f"known models: {', '.join(ALL_MODELS)}"}

    off = [m for m in wanted if not MODEL_SWITCHES[m]()]
    if off:
        # Switched off is a billing decision taken on the server. Saying so
        # beats running and returning an audit with a silent column in it.
        return {"error": "those models are switched off", "detail": ", ".join(off)}

    # Which models this audit already ran, read from the rows themselves rather
    # than taken on the caller's word. A row carrying a model's key is a row
    # that model was asked for, answer or no answer — which is exactly the
    # question, and the rows cannot be out of date about their own contents.
    ran_before = {m for r in previous for m in ALL_MODELS if m in r}

    # Three outcomes, not two. `skipped` is a model that had nothing left to
    # answer; `unavailable` is one this market cannot be measured on at all.
    # Folding the second into `added` is what put Copilot and AI Mode on a
    # Russian dashboard under "didn't respond": they were never asked.
    added, skipped, unavailable = [], [], []
    citations_new: list[dict] = []
    for m in wanted:
        # Only the prompts this model has no answer for.
        #
        # This is the whole economy of the endpoint. A model that answered nine
        # of ten is topped up by one; a model that answered none is measured on
        # all of them; and a model already complete costs nothing and is told
        # so. Re-running the model wholesale would be simpler and would buy
        # nine answers that are already paid for and already on screen.
        # A prompt already known to have nothing there is not a gap. Buying it
        # again returns the same nothing, at the same price, for ever — which
        # is what this did before the two kinds of silence were told apart.
        gaps = [(r.get("prompt") or "").strip() for r in previous
                if (r.get("prompt") or "").strip()
                and not ((r.get(m) or {}).get("answer") or "").strip()
                and not (r.get(m) or {}).get("absent")]
        if not gaps:
            skipped.append(m)
            continue

        sub = AuditRequest(**{**request.model_dump(
            exclude={"previous_results", "previous_citations", "add_models",
                     "extra_prompts", "custom_prompts", "models"}),
            "custom_prompts": gaps, "extra_prompts": [], "models": [m],
            "skip_recommendations": True})
        measured = await run_audit(sub)
        if not isinstance(measured, dict) or "results" not in measured:
            return {"error": f"could not measure {m}", "detail": str(measured)[:300]}

        # Did the sub-audit actually ask it? `selected_models` drops a model
        # the market cannot carry, and run_audit reports that honestly — but
        # this loop was not reading the report. It appended the model to
        # `added` regardless, which put it into `running`, which gave it a
        # `model_status` entry with zero answers, which the dashboard
        # displayed as a model that did not respond. It responded to nothing,
        # because nobody asked it anything.
        sub_status = (measured.get("model_status") or {}).get(m) or {}
        if sub_status.get("selected") is False:
            unavailable.append(m)
            print(f"  {m}: {sub_status.get('error') or 'not measured in this market'}")
            continue

        # Graft the model's own block into the rows already held, matched on the
        # prompt. Only that block: everything else on the row — prompt_type,
        # search volume — was settled by the original run and must not be
        # recomputed from a sub-audit that knows less about the brand.
        fresh = {(r.get("prompt") or "").strip().lower(): r.get(m)
                 for r in measured["results"]}
        for row in previous:
            key = (row.get("prompt") or "").strip().lower()
            if key in fresh and fresh[key] is not None:
                row[m] = fresh[key]
        added.append(m)
        citations_new.extend(measured.get("citations", []))

    if not added:
        # Two reasons for the same empty hands, and they are not the same news
        # to the person reading. "Already complete" means the work is done;
        # "cannot be measured here" means it never can be, in this market, and
        # telling them the first when it is the second sends them to press the
        # button again.
        if unavailable and not skipped:
            return {"error": "those models are not measured in this market",
                    "detail": ", ".join(unavailable),
                    "unavailable": unavailable}
        return {"error": "those models already answered every prompt",
                "detail": ", ".join(skipped + unavailable),
                "unavailable": unavailable}

    running = sorted(ran_before | set(added))
    competitors, competitor_domains = [], {}
    for c in request.competitor_list:
        for i, n in enumerate([x.strip() for x in c.name.split(",") if x.strip()]):
            competitors.append(n)
            sites = [w.strip() for w in c.website.split(",") if w.strip()]
            site = sites[i] if i < len(sites) else (sites[0] if len(sites) == 1 else "")
            if site:
                competitor_domains[n] = extract_domain(
                    site if site.startswith("http") else "https://" + site)
    if not competitors:
        competitors = [n.strip() for c in request.competitors for n in c.split(",") if n.strip()]

    clean_brand = request.brand
    brand_domain = extract_domain(request.website) if request.website else ""
    # The same function the ordinary audit uses, so a topped-up audit and a
    # fresh one over the same answers cannot report different numbers.
    totals = aggregate_audit(previous, running, request.brand, clean_brand,
                             competitors, competitor_domains, brand_domain)

    # Keyed by page, because a record is a page now. Keying by domain would
    # fold every page of a site into whichever one arrived first — the exact
    # collapse this change exists to undo.
    by_page = {c["url"]: dict(c) for c in (request.previous_citations or [])}
    for c in citations_new:
        cur = by_page.get(c["url"])
        if cur:
            merge_citation(cur, c)
        else:
            by_page[c["url"]] = dict(c)
    citations = sorted(by_page.values(), key=lambda x: x.get("total", 0), reverse=True)[:MAX_CITED_PAGES]

    print(f"  added models {added} over {len(previous)} prompts"
          + (f", already complete: {skipped}" if skipped else "")
          + (f", not in this market: {unavailable}" if unavailable else ""))

    # Rebuilt here, and the reason is worth keeping.
    #
    # The first version returned the recalculated figures and left this out.
    # The caller merges the response over the audit it holds, so a field that
    # is absent is a field that keeps its old value: the score moved, the
    # denominator moved, and the banner above them went on saying the model had
    # not responded — about answers that were by then on the page.
    #
    # Anything derived from the answers has to come back with them.
    answered_by = totals["answers_by_model"]
    absent_by = totals["absent_by_model"]
    model_status = {
        m: {"ok": answered_by.get(m, 0) > 0,
            "enabled": MODEL_SWITCHES[m](),
            "selected": m in running,
            "answered": answered_by.get(m, 0),
            "asked": len(previous) if m in running else 0,
            "absent": absent_by.get(m, 0),
            # Only for models actually asked just now. MODEL_ERRORS is global
            # and the sub-audit cleared it, so it knows nothing about why a
            # model we did not touch was quiet last time — and inventing a
            # reason is worse than leaving the field empty next to a count
            # that already says what happened.
            "error": (model_error(m, True) if m in added
                      else (None if m in running else "not selected for this audit"))}
        for m in ALL_MODELS
    }

    return {**totals,
            "results": previous,
            "citations": citations,
            "models_run": running,
            "model_status": model_status,
            "models_answered": [m for m in running if answered_by.get(m, 0)],
            "models_used": {m: MODEL_VERSIONS[m]() for m in ALL_MODELS},
            "added_models": added,
            "already_complete": skipped,
            # The added answers were collected now, not when the rest were.
            # Models revise what they say, so a score mixing the two is mixing
            # two moments, and whoever reads it later should be able to see
            # that rather than infer it from the run date.
            "models_measured_at": {m: datetime.now(timezone.utc).isoformat()
                                   for m in added},
            # The caller keeps its own: these were not regenerated.
            "recommendations": "",
            "extended_at": datetime.now(timezone.utc).isoformat()}


@app.post("/clear-cache", dependencies=[Depends(caller)])
async def clear_cache():
    n = len(AUDIT_CACHE) + len(PROMPT_CACHE)
    AUDIT_CACHE.clear()
    PROMPT_CACHE.clear()
    return {"cleared": n}

@app.get("/debug-prompt", dependencies=[Depends(caller)])
async def debug_prompt(q: str = "best AI visibility tracking tools", country: str = ""):
    try:
        response = await openai_client().responses.create(
            model=OPENAI_SEARCH_MODEL,
            tools=[search_tool(country)],
            input=q,
            max_output_tokens=MAX_ANSWER_TOKENS,
        )
        text = response.output_text or ""
        usage = getattr(response, "usage", None)
        rt = None
        if usage is not None:
            d = getattr(usage, "output_tokens_details", None)
            rt = getattr(d, "reasoning_tokens", None) if d else None
        return {
            "model": OPENAI_SEARCH_MODEL,
            "max_output_tokens": MAX_ANSWER_TOKENS,
            "status": getattr(response, "status", None),
            "incomplete_reason": getattr(getattr(response, "incomplete_details", None), "reason", None),
            "text_chars": len(text),
            "text_preview": text[:300],
            "output_tokens": getattr(usage, "output_tokens", None) if usage else None,
            "reasoning_tokens": rt,
            "urls": _collect_response_urls(response),
        }
    except Exception as e:
        return {"error": str(e)[:500]}
# ─────────────────────────────────────────────────────────────
# Source gap: do the pages the models cite actually mention you?
# ─────────────────────────────────────────────────────────────

# Six meant a ten-page check ran as two waves, and the second wave could not
# start until the slowest page of the first had finished or timed out. A
# measured run took five seconds for ten pages with nothing slow in it; one
# stalled page would have made it seventeen, and two in different waves
# twenty-four.
#
# Twelve puts a normal check in a single wave, so the wall time is the slowest
# page rather than the sum of two batches. These requests go to a dozen
# different hosts, not repeatedly at one vendor, so this is not the fan-out that
# got the DataForSEO account suspended — that was many requests at one API.
#
# The endpoint caps the list at 25 URLs, so the worst case stays two waves.
SOURCE_CHECK_CONCURRENCY = int(os.getenv("SOURCE_CHECK_CONCURRENCY", "12"))
# Left alone deliberately. Lowering it would turn slow-but-working pages into
# "unreadable", which is a worse answer than a slow one — and with a single wave
# this is now the ceiling for the whole check rather than for each batch.
SOURCE_CHECK_TIMEOUT = 12
SOURCE_BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


class _PageText(HTMLParser):
    """Readable text only. Scripts and styles would produce false positives
    when searching a page for a brand name."""

    SKIP = {"script", "style", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            t = data.strip()
            if t:
                self.parts.append(t)

    def text(self):
        return " ".join(self.parts)


def _reason_for_status(code: int) -> str:
    if code == 403:
        return "the site blocked us (403) - bot protection such as Cloudflare"
    if code == 404:
        return "page no longer exists (404)"
    if code in (401, 402):
        return "needs a login or paid subscription"
    if code == 429:
        return "the site rate-limited us (429) - try again later"
    if 500 <= code < 600:
        return f"the site returned a server error ({code})"
    return f"unexpected response ({code})"


# ─────────────────────────────────────────────────────────────
# Page check: why the models do not name you, and what to change
#
# The visibility audit answers "are we named". This answers "why not", by
# reading the page the way a retrieval system reads it and comparing it with
# the pages of competitors the audit found ARE named.
#
# Everything here except the fetching is a pure function, so it can be tested
# on fixtures instead of on live sites.
# ─────────────────────────────────────────────────────────────

PAGE_CHECK_TIMEOUT = 12.0

# The crawlers that actually matter for being named in an assistant's answer.
# Grouped by who operates them, because a robots.txt fix is written per group.
AI_CRAWLERS = {
    "OpenAI": ["GPTBot", "OAI-SearchBot", "ChatGPT-User"],
    "Anthropic": ["ClaudeBot", "Claude-Web", "Claude-User", "Claude-SearchBot", "anthropic-ai"],
    "Perplexity": ["PerplexityBot", "Perplexity-User"],
    "Google": ["Google-Extended"],
    "Common Crawl": ["CCBot"],
    # The crawler behind Yandex's generative answer. YandexAdditional is the
    # one a site can refuse without losing ordinary Yandex indexing, which is
    # exactly the choice a robots.txt fix has to describe.
    "Yandex": ["YandexBot", "YandexAdditional"],
}
AI_CRAWLER_FLAT = [a for group in AI_CRAWLERS.values() for a in group]


class _PageFacts(HTMLParser):
    """Everything about a page that affects whether it gets retrieved.

    Deliberately not just the text: where a phrase sits matters far more than
    how often it occurs, and that is exactly what the text alone cannot show.
    """

    SKIP = {"script", "style", "noscript", "svg"}
    HEADINGS = {"h1", "h2", "h3"}

    def __init__(self):
        super().__init__()
        self.title = ""
        self.meta_description = ""
        self.meta_robots = ""
        self.canonical = ""
        # Filled in by the fetcher, not the parser: both come from the response
        # rather than the markup, and both change what the markup means. A
        # canonical is judged against the URL that actually answered, and
        # X-Robots-Tag says noindex just as loudly as the meta tag does.
        self.final_url = ""
        self.x_robots_tag = ""
        self.headings: list[tuple[str, str]] = []     # (tag, text)
        self.jsonld: list[str] = []
        self.body_parts: list[str] = []
        self._skip = 0
        self._capture = None                          # "title" | "h1".. | "jsonld"
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            name = a.get("name", "").lower()
            if name == "description" and not self.meta_description:
                self.meta_description = a.get("content", "").strip()
            elif name == "robots":
                self.meta_robots = a.get("content", "").strip().lower()
        elif tag == "link":
            # `rel` is a space-separated list by spec, so a plain == misses
            # rel="canonical alternate", which is rarer but valid.
            if "canonical" in a.get("rel", "").lower().split() and not self.canonical:
                self.canonical = a.get("href", "").strip()
        elif tag == "script":
            if a.get("type", "").lower() == "application/ld+json":
                self._capture, self._buf = "jsonld", []
                return                                # capture, do not skip
            self._skip += 1
        elif tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._capture, self._buf = "title", []
        elif tag in self.HEADINGS:
            self._capture, self._buf = tag, []

    def handle_endtag(self, tag):
        if tag == "script" and self._capture == "jsonld":
            self.jsonld.append("".join(self._buf).strip())
            self._capture, self._buf = None, []
            return
        if tag in self.SKIP and self._skip:
            self._skip -= 1
            return
        if self._capture == tag or (tag == "title" and self._capture == "title"):
            text = " ".join(" ".join(self._buf).split())
            if tag == "title":
                self.title = text
            elif text:
                self.headings.append((tag, text))
            self._capture, self._buf = None, []

    def handle_data(self, data):
        if self._capture:
            self._buf.append(data)
        if not self._skip:
            t = data.strip()
            if t:
                self.body_parts.append(t)

    # ── derived ──
    def body_text(self) -> str:
        return " ".join(self.body_parts)

    def h1(self) -> str:
        return next((t for tag, t in self.headings if tag == "h1"), "")

    def questions(self) -> list[str]:
        return [t for _, t in self.headings if t.rstrip().endswith("?")]

    def has_faq_schema(self) -> bool:
        return any("faqpage" in b.lower() for b in self.jsonld)

    def schema_types(self) -> list[str]:
        found = []
        for block in self.jsonld:
            for m in re.finditer(r'"@type"\s*:\s*"([^"]+)"', block):
                if m.group(1) not in found:
                    found.append(m.group(1))
        return found


def _stem(word: str) -> str:
    """Crude stem so Russian cases match: программа / программы / программу.

    A real morphological analyser would be better, but it is a dependency and a
    deployment risk for a gain that does not change any verdict here — the
    endings we need to survive are two or three characters long.
    """
    w = word.lower().strip("«»\"'.,:;!?()[]")
    if len(w) <= 4:
        return w
    return w[:-2] if len(w) <= 7 else w[:-3]


def term_pattern(term: str) -> re.Pattern:
    """Match a multi-word term across inflections and a little word order slack."""
    stems = [re.escape(_stem(w)) for w in term.split() if w.strip()]
    if not stems:
        return re.compile(r"(?!)")                    # matches nothing
    return re.compile(r"\w*".join(f"{s}\\w*" for s in stems).replace(r"\w*\w*", r"\w*[\s\-]*"),
                      re.IGNORECASE | re.UNICODE)


def term_placement(facts: _PageFacts, terms: list[str]) -> dict:
    """Where the category term sits, which is what decides retrieval.

    Frequency is recorded but deliberately not scored: a page can name the
    category forty times in its case studies and still declare itself to be
    something else in the only three places that are read as a declaration.
    """
    pats = [(t, term_pattern(t)) for t in terms if t.strip()]
    body = facts.body_text()
    hit = lambda s: any(p.search(s or "") for _, p in pats)
    return {
        "in_title": hit(facts.title),
        "in_h1": hit(facts.h1()),
        "in_meta_description": hit(facts.meta_description),
        "in_any_heading": any(hit(t) for _, t in facts.headings),
        "body_occurrences": sum(len(p.findall(body)) for _, p in pats),
        "title": facts.title,
        "h1": facts.h1(),
        "meta_description": facts.meta_description,
    }


# ── robots.txt ──

def parse_robots(text: str) -> dict:
    """{'agents': {ua_lower: [(allow|disallow, path)]}, 'sitemaps': [...]}"""
    agents: dict[str, list[tuple[str, str]]] = {}
    sitemaps: list[str] = []
    current: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        field, _, value = line.partition(":")
        field, value = field.strip().lower(), value.strip()
        if field == "user-agent":
            # Consecutive User-agent lines share one group of rules.
            if current and agents.get(current[-1]):
                current = []
            current.append(value.lower())
            agents.setdefault(value.lower(), [])
        elif field in ("allow", "disallow") and current:
            for ua in current:
                agents[ua].append((field, value))
        elif field == "sitemap":
            sitemaps.append(value)
    return {"agents": agents, "sitemaps": sitemaps}


def _robots_path_match(rule: str, path: str) -> int:
    """Length of the matched prefix, or -1. Supports * and a trailing $."""
    if rule == "":
        return -1                                      # an empty Disallow allows all
    anchored = rule.endswith("$")
    body = rule[:-1] if anchored else rule
    regex = "".join(".*" if ch == "*" else re.escape(ch) for ch in body)
    m = re.match(regex + ("$" if anchored else ""), path)
    return len(body) if m else -1


def robots_allows(parsed: dict, agent: str, path: str) -> tuple[bool, str]:
    """Longest-match wins, Allow wins ties — the convention crawlers follow.

    Returns (allowed, which_group). The group matters for the report: 'no rules
    for you, falling back to *' is a different situation from 'you are named'.
    """
    agents = parsed["agents"]
    key = agent.lower() if agent.lower() in agents else ("*" if "*" in agents else "")
    if not key:
        return True, "no robots.txt rules at all"
    best_allow = best_disallow = -1
    for kind, rule in agents[key]:
        n = _robots_path_match(rule, path)
        if n < 0:
            continue
        if kind == "allow":
            best_allow = max(best_allow, n)
        else:
            best_disallow = max(best_disallow, n)
    allowed = best_allow >= best_disallow
    return allowed, ("named explicitly" if key == agent.lower() else "falls back to *")


async def fetch_page_facts(client, url: str) -> tuple[_PageFacts | None, str]:
    try:
        r = await client.get(url, follow_redirects=True, timeout=PAGE_CHECK_TIMEOUT,
                             headers={"User-Agent": SOURCE_BROWSER_UA})
    except httpx.TimeoutException:
        return None, f"took longer than {PAGE_CHECK_TIMEOUT:.0f}s to respond"
    except httpx.ConnectError:
        return None, "could not connect"
    except Exception as exc:
        return None, f"fetch failed ({type(exc).__name__})"
    if r.status_code != 200:
        return None, _reason_for_status(r.status_code)
    facts = _PageFacts()
    try:
        facts.feed(r.text)
    except Exception:
        return None, "page markup could not be parsed"
    # After redirects, because a canonical has to be judged against the URL that
    # actually answered: a site that sends / to /ru/ would otherwise look like
    # it was pointing every page somewhere else.
    facts.final_url = str(r.url)
    facts.x_robots_tag = (r.headers.get("x-robots-tag") or "").strip().lower()
    return facts, ""


async def fetch_robots(client, origin: str) -> tuple[dict, str]:
    try:
        r = await client.get(origin.rstrip("/") + "/robots.txt",
                             follow_redirects=True, timeout=PAGE_CHECK_TIMEOUT,
                             headers={"User-Agent": SOURCE_BROWSER_UA})
    except Exception as exc:
        return {"agents": {}, "sitemaps": []}, f"could not read robots.txt ({type(exc).__name__})"
    if r.status_code == 404:
        # Not an error: no robots.txt means everything is permitted.
        return {"agents": {}, "sitemaps": [], "missing": True}, ""
    if r.status_code != 200:
        return {"agents": {}, "sitemaps": []}, f"robots.txt returned {r.status_code}"
    return parse_robots(r.text), ""


# ── the checks ──

def check_self_declaration(place: dict, rivals: list[dict], brand: str,
                           terms: list[str], missed: list[dict]) -> dict | None:
    """The page says what it is in three places. Does it say the category?"""
    if place["in_title"] and place["in_h1"] and place["in_meta_description"]:
        return None
    term = terms[0] if terms else ""
    missing = [f for f, k in (("title", "in_title"), ("H1", "in_h1"),
                              ("meta description", "in_meta_description")) if not place[k]]
    rivals_with = [r["name"] for r in rivals if r["placement"].get("in_title")]

    proposed_title = f"{brand} — {term}".strip(" —")
    if place["title"] and term:
        tail = place["title"].split("—")[-1].strip()
        # Titles very often already end in the brand ("… — BATTLE START"). Carrying
        # that tail over would print the brand twice in the suggested title, and the
        # suggestion is meant to be pasted in as-is.
        if tail and name_to_slug(tail) != name_to_slug(brand):
            proposed_title = f"{brand} — {term}: {tail}"

    # The term can be absent from the body as well as the three declarations, and
    # then there is no contrast to draw: "appears 0 times in the body, but not in
    # the title" asserts a difference between two absences.
    n = place["body_occurrences"]
    if n:
        found = (f"'{term}' appears {n} time(s) in the body, "
                 f"but not in the {join_list(missing, 'or')}.")
    elif len(missing) == 3:
        found = (f"'{term}' does not appear anywhere on the page — not in the "
                 f"title, the H1, the meta description, or the body.")
    else:
        found = (f"'{term}' is missing from the {join_list(missing, 'and')}, "
                 f"and does not appear in the body either.")

    return {
        "id": "self_declaration",
        "severity": "high",
        # The facts the wording was derived from. A client renders its own
        # sentence from these; the English below is a fallback, not the source
        # of truth, so a Russian interface does not end up showing English.
        "facts": {"term": term, "body_occurrences": place["body_occurrences"],
                  "missing": missing},
        "title": "The page does not declare the category it competes in",
        "found": found,
        "why": ("A model answering a category question matches on what the page declares "
                "itself to be, not on how often a phrase occurs further down. Frequency in "
                "body copy and case studies does not substitute for the title, the H1 and "
                "the description — and a page can lead on those three with far fewer "
                "mentions overall and still be the one named."),
        "affects_prompts": [m["text"] for m in missed
                            if m.get("type") in ("comparison", "commercial", "vertical")][:6],
        "competitors_doing_it": rivals_with,
        "changes": [
            {"field": "title", "where": "<head><title>",
             "current": place["title"], "proposed": proposed_title},
            {"field": "h1", "where": "first <h1> on the page",
             "current": place["h1"], "proposed": term.capitalize() if term else ""},
            {"field": "meta_description", "where": '<meta name="description">',
             "current": place["meta_description"],
             "proposed": (f"{brand} — {term}. " + (place["meta_description"] or ""))[:300].strip()},
        ],
    }


def check_question_content(facts: _PageFacts, rivals: list[dict],
                           missed: list[dict]) -> dict | None:
    """Question-shaped prompts need question-shaped content to land on."""
    asked = [m for m in missed if m.get("type") in ("problem", "commercial", "technical")]
    if not asked:
        return None
    own_questions = facts.questions()
    if own_questions and facts.has_faq_schema():
        return None
    rivals_with = [r["name"] for r in rivals
                   if r["questions"] or r["has_faq_schema"]]
    return {
        "id": "question_content",
        "severity": "high" if not own_questions else "medium",
        "facts": {"own_questions": len(own_questions),
                  "has_faq_schema": facts.has_faq_schema(),
                  "lost_questions": len(asked)},
        "title": "No question-shaped content for the questions you are losing",
        "found": (f"{len(own_questions)} heading(s) on the page are phrased as a question"
                  + ("" if facts.has_faq_schema() else ", and there is no FAQPage markup")
                  + f". {len(asked)} of the prompts you were not named in are questions."),
        "why": ("A model answering a question prefers a passage that is itself that question "
                "followed by an answer. Prose that contains the answer without ever asking "
                "the question is harder to retrieve for it, which is why an FAQ outperforms "
                "a better-written page without one."),
        "affects_prompts": [m["text"] for m in asked][:8],
        "competitors_doing_it": rivals_with,
        "changes": [
            {"field": "faq", "where": "a new FAQ section, with FAQPage JSON-LD",
             "current": "; ".join(own_questions[:5]),
             # The questions are the prompts the brand actually lost, not invented ones.
             "proposed": "\n".join(m["text"] for m in asked[:8])},
        ],
    }


def check_ai_crawlers(parsed: dict, path: str, rivals: list[dict],
                      model_results: dict | None = None) -> dict | None:
    blocked, unnamed = [], []
    blocked_operators: list[str] = []
    for operator, agents in AI_CRAWLERS.items():
        for agent in agents:
            allowed, how = robots_allows(parsed, agent, path)
            if not allowed:
                blocked.append(f"{agent} ({operator})")
                if operator not in blocked_operators:
                    blocked_operators.append(operator)
            elif how == "falls back to *":
                unnamed.append(agent)
    if not blocked and not unnamed:
        return None
    rivals_naming = [r["name"] for r in rivals if r.get("names_ai_crawlers")]

    # ── the measured consequence, where there is one ──
    #
    # This is the pairing nobody can make from one side alone: a blocked
    # crawler is a fact about the markup, and a model naming you less often is
    # a fact about the answers. Put together on one line they stop being
    # advice. A tool that only reads pages cannot say it; nor can one that only
    # asks models.
    #
    # Stated as what was measured, not as a cause. The block is a sufficient
    # reason for the gap, but it is not the only possible one, and a sentence
    # that claims more than the data does is worth less than the data.
    scores = _model_scores(model_results or {})
    blocked_models = [m for op in blocked_operators
                      for m in CRAWLER_OPERATOR_MODELS.get(op, []) if m in scores]
    allowed_models = [m for m in scores if m not in blocked_models]
    evidence = ""
    if blocked_models and allowed_models:
        worst = min(blocked_models, key=lambda k: scores[k][0] / scores[k][1])
        best = max(allowed_models, key=lambda k: scores[k][0] / scores[k][1])
        # Only when the one you block does worse than one you allow. Equal
        # figures are not evidence of anything, and printing them would be
        # dressing a coincidence as a finding.
        if scores[worst][0] / scores[worst][1] < scores[best][0] / scores[best][1]:
            evidence = (f"In this audit {_phrase(worst, scores)} answers, while "
                        f"{_phrase(best, scores)} — and you allow {MODEL_LABELS.get(best, best)}'s "
                        f"crawler. ")
    lines = ["# Assistants that answer questions about your category",
             *[f"User-agent: {a}" for a in AI_CRAWLER_FLAT],
             f"Allow: {path}", ""]
    if not parsed.get("sitemaps"):
        lines.append("Sitemap: https://YOUR-DOMAIN/sitemap.xml")
    return {
        "id": "ai_crawlers",
        "severity": "high" if blocked else "low",
        "facts": {"blocked": blocked, "unnamed": len(unnamed),
                  "total_agents": len(AI_CRAWLER_FLAT),
                  "has_sitemap": bool(parsed.get("sitemaps")),
                  # The pairing, as data rather than as a sentence, so the
                  # Russian side builds its own line instead of translating
                  # one. Empty when the models did not actually differ.
                  "evidence": ({"blocked_model": worst, "blocked_named": scores[worst][0],
                                "blocked_answers": scores[worst][1],
                                "allowed_model": best, "allowed_named": scores[best][0],
                                "allowed_answers": scores[best][1]} if evidence else {})},
        "title": ("AI crawlers are blocked from this page" if blocked
                  else ("No robots.txt rules name the AI crawlers" if len(unnamed) == len(AI_CRAWLER_FLAT)
                        else "Some AI crawlers have no rules of their own")),
        "found": (f"Blocked: {', '.join(blocked)}. " if blocked else "")
                 + evidence
                 + (f"{len(unnamed)} AI crawler(s) have no rules of their own and fall back "
                    f"to the wildcard group. " if unnamed else "")
                 + ("No sitemap is declared." if not parsed.get("sitemaps") else ""),
        "why": ("A blocked crawler cannot be fixed by any amount of content work — it is the "
                "one failure that makes everything else pointless. Crawlers with no rules of "
                "their own are not blocked, so this is not urgent on its own; it matters "
                "because a wildcard group written for search engines can disallow paths for "
                "reasons that no longer apply, and because naming them is how competitors "
                "signal they are paying attention."),
        "affects_prompts": [],
        "competitors_doing_it": rivals_naming,
        "changes": [{"field": "robots.txt", "where": "/robots.txt",
                     "current": "", "proposed": "\n".join(lines)}],
    }


def _same_page(a: str, b: str) -> bool:
    """Whether two URLs name the same page for indexing purposes.

    Scheme and `www.` are not a difference a canonical is trying to express,
    and neither is a trailing slash. The query is kept: ?id=4 is a different
    page, and dropping it would hide a canonical that collapses a catalogue
    onto one item.
    """
    def norm(u: str) -> str:
        p = urlparse(u)
        host = p.netloc.lower().removeprefix("www.")
        path = (p.path or "/").rstrip("/") or "/"
        return f"{host}{path}?{p.query}" if p.query else f"{host}{path}"
    return norm(a) == norm(b)


def check_indexable(facts: _PageFacts, url: str) -> dict | None:
    """Whether the page tells crawlers to ignore it, or to count another page.

    Separate from robots.txt on purpose. robots.txt controls fetching; these
    two control what a fetched page is worth, and they fail quietly — the page
    loads perfectly in a browser and still asks not to be counted.
    """
    directives = f"{facts.meta_robots} {facts.x_robots_tag}"
    noindex = "noindex" in directives
    none_directive = re.search(r"(^|[\s,])none([\s,]|$)", directives) is not None

    base = facts.final_url or url
    canonical_raw = facts.canonical.strip()
    # Relative hrefs are legal and common. Resolved against the URL that
    # answered, so ../ lands where the browser would put it.
    canonical_abs = urljoin(base, canonical_raw) if canonical_raw else ""
    elsewhere = bool(canonical_abs) and not _same_page(canonical_abs, base)

    if not (noindex or none_directive or elsewhere):
        return None

    blocking = noindex or none_directive

    # Computed once and reused in both the sentence and the facts. They were
    # two separate tests before, and the facts one only looked for "noindex" —
    # so a page saying `content="none"` produced a finding whose facts claimed
    # it came from nowhere, and the Russian side, which builds its sentence
    # from the facts, printed an empty list of places.
    def _says_no(value: str) -> bool:
        return "noindex" in value or re.search(r"(^|[\s,])none([\s,]|$)", value) is not None

    in_meta = _says_no(facts.meta_robots)
    in_header = _says_no(facts.x_robots_tag)

    found = []
    if blocking:
        where = (['<meta name="robots">'] if in_meta else []
                 ) + (["the X-Robots-Tag header"] if in_header else [])
        found.append(f"This page asks not to be indexed, in {' and '.join(where)}.")
    if elsewhere:
        found.append(f"Its canonical points at {canonical_abs}, not at itself.")

    changes = []
    if blocking:
        changes.append({"field": "robots directive", "where": '<meta name="robots"> / X-Robots-Tag',
                        "current": (facts.meta_robots or facts.x_robots_tag),
                        "proposed": "Remove noindex from this page, or drop the tag entirely."})
    if elsewhere:
        changes.append({"field": "canonical", "where": '<link rel="canonical">',
                        "current": canonical_raw,
                        "proposed": f'<link rel="canonical" href="{base}">'})

    return {
        "id": "indexable",
        # A noindex is the loudest thing a page can say. A canonical elsewhere
        # is often deliberate — a duplicate, a print view — so it is flagged
        # without being called an error.
        "severity": "high" if blocking else "medium",
        "facts": {"noindex": blocking, "canonical": canonical_abs if elsewhere else "",
                  "in_meta": in_meta, "in_header": in_header, "page": base},
        "title": ("This page asks not to be indexed" if blocking
                  else "This page says another page is the real one"),
        "found": " ".join(found),
        "why": ("Assistants retrieve from indexes built on exactly these signals, so a page "
                "carrying either one competes as a copy or not at all — and both fail "
                "silently: the page looks perfect in a browser." if blocking else
                "A canonical hands the credit to the page it names. If that is intentional, "
                "the page it names is the one to check and to improve; if it is left over "
                "from a template, this page is working for another URL."),
        "affects_prompts": [],
        "competitors_doing_it": [],
        "changes": changes,
    }


# Which model in this product each crawler operator feeds. Anthropic and Common
# Crawl are deliberately absent: we do not ask Claude, and Common Crawl feeds
# many models indirectly, so for those two a block has no figure to point at
# and saying nothing beats implying one.
CRAWLER_OPERATOR_MODELS = {
    "OpenAI": ["chatgpt"],
    "Google": ["gemini", "ai_overview", "ai_mode"],
    "Perplexity": ["perplexity"],
    # bingbot is what grounds the Copilot summary, so blocking it is what costs
    # visibility there — msnbot is the same crawler's older name.
    "Microsoft": ["copilot"],
    # YandexBot is what feeds the generative answer, so blocking it is what
    # costs visibility there.
    "Yandex": ["yandex"],
}

MODEL_LABELS = {
    "chatgpt": "ChatGPT", "gemini": "Gemini", "perplexity": "Perplexity",
    "claude": "Claude",
    "deepseek": "DeepSeek", "ai_overview": "Google AI Overview",
    "copilot": "Copilot",
    "ai_mode": "Google AI Mode",
    "yandex": "Яндекс Нейро",
}


def _model_scores(model_results: dict) -> dict[str, tuple[int, int]]:
    """{model: (named, answers)} for the models that actually answered.

    A model with no answers is dropped rather than carried as a zero: nothing
    below should be allowed to say "names you in 0 of 0".
    """
    out = {}
    for key, v in (model_results or {}).items():
        if not isinstance(v, dict):
            continue
        answers = int(v.get("answers") or 0)
        if answers > 0:
            out[key] = (int(v.get("named") or 0), answers)
    return out


def _phrase(key: str, scores: dict) -> str:
    named, answers = scores[key]
    return f"{MODEL_LABELS.get(key, key)} names you in {named} of {answers}"


def check_js_rendered(facts: _PageFacts, model_results: dict | None = None) -> dict | None:
    body = facts.body_text()
    if len(body) >= 400:
        return None

    scores = _model_scores(model_results or {})
    spread = ""
    if len(scores) >= 2:
        ranked = sorted(scores, key=lambda k: scores[k][0] / scores[k][1])
        worst, best = ranked[0], ranked[-1]
        # Only when the models actually disagree. Two models that both name you
        # three times out of eight say nothing about rendering, and printing it
        # anyway would dress a non-finding as evidence.
        if scores[worst][0] / scores[worst][1] < scores[best][0] / scores[best][1]:
            spread = (f" Across this audit, {_phrase(worst, scores)} answers and "
                      f"{_phrase(best, scores)} — which is the shape this produces, "
                      f"since the models differ in whether they render a page before reading it.")

    return {
        "id": "js_rendered",
        "severity": "high",
        "facts": {"body_chars": len(body),
                  "models": {k: {"named": v[0], "answers": v[1]} for k, v in scores.items()}},
        "title": "The page has almost no text until JavaScript runs",
        "found": f"Only {len(body)} characters of text are present in the HTML itself." + spread,
        "why": ("Most crawlers that feed assistants do not run JavaScript, so they see an "
                "empty page. Nothing else on this list can help while this is true."),
        "affects_prompts": [],
        "competitors_doing_it": [],
        "changes": [{"field": "rendering", "where": "the build",
                     "current": f"{len(body)} characters server-rendered",
                     "proposed": "Server-render or prerender this page so the text is in the HTML."}],
    }


# ── endpoint ──

class KeywordResearchRequest(BaseModel):
    # One per line in the UI; split before it gets here.
    keywords: list[str] = []
    country: str = ""


async def keyword_difficulty(keywords: list[str], country: str = "") -> dict:
    """How hard each phrase is to rank for organically, 0-100.

    A different number from the `competition` that comes with search volume:
    that one counts advertisers bidding, this one estimates the chance of
    reaching the organic top ten. They are routinely confused, and a tool that
    shows one under the other's name is worse than a tool that shows neither.

    This endpoint requires a language, unlike the volume one, which must not be
    given one.
    """
    if not KEYWORD_VOLUME_ENABLED or dataforseo_locked() or not keywords:
        return {}
    location, language = dataforseo_market(country)
    try:
        async with _dataforseo_gate:
            if dataforseo_locked():
                return {}
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    "https://api.dataforseo.com/v3/dataforseo_labs/google/bulk_keyword_difficulty/live",
                    auth=(DATAFORSEO_LOGIN, DATAFORSEO_PASSWORD),
                    json=[{"keywords": keywords[:1000],
                           "location_name": location,
                           "language_code": language}],
                )
        if resp.status_code >= 400:
            print(f"keyword difficulty {resp.status_code}: {resp.text[:200]}")
            if resp.status_code in (401, 402, 403, 429):
                _lock_dataforseo(dataforseo_reason(resp))
            return {}
        task = (resp.json().get("tasks") or [{}])[0]
        if task.get("status_code", 20000) >= 40000:
            print(f"keyword difficulty task failed: {task.get('status_code')} "
                  f"{task.get('status_message', '')[:200]}")
            if task.get("status_code") in DATAFORSEO_FATAL:
                _lock_dataforseo(f"{task.get('status_code')} "
                                 f"{task.get('status_message', '')[:200]}".strip())
            return {}
        out: dict = {}
        for result in (task.get("result") or []):
            for item in ((result or {}).get("items") or []):
                if not isinstance(item, dict):
                    continue
                kw = (item.get("keyword") or "").strip().lower()
                kd = item.get("keyword_difficulty")
                # Absent rather than zero: 0 is a real difficulty score meaning
                # "trivial to rank for", not "we do not know".
                if kw and isinstance(kd, int):
                    out[kw] = kd
        return out
    except Exception as e:
        print(f"keyword difficulty error: {e}")
        return {}


@app.get("/models")
def models():
    """The models an audit can run right now.

    Served, for the same reason `/markets` is: the server owns the switches,
    and anything the browser hardcodes about them goes stale. It went stale
    immediately — an audit run before a model existed has no trace of it in
    `model_status`, so the dashboard had no way to learn that a new model was
    available and could be added to that audit without running it again.

    Public. It is a list of model names, and the signed-out landing page
    offers the same choice.
    """
    return {"models": [
        {"key": m,
         "label": MODEL_LABELS.get(m, m),
         # Measured, but scored on its own; see SEPARATE_SCORE. The interface
         # needs to know, or it will offer to add a model to a headline the
         # model will never appear in.
         "separate": m in SEPARATE_SCORE}
        for m in available_models()]}


@app.get("/markets")
async def markets():
    """The markets an audit can be run in.

    Served rather than hardcoded in the dashboard so there is one list. Every
    other model list in this codebase was duplicated into the frontend at some
    point, and every one of them drifted — this one included: it was written
    here for the keyword page, gated to admins, and the audit form went on
    carrying its own copy. Two of the countries in that copy had no entry on
    this side at all, so picking them quietly produced United States results.

    Public, and deliberately. It is a list of country names, it is what the
    signed-out landing page builds its dropdown from, and an audit form that
    cannot name its markets until someone signs in is worse than useless.
    """
    await load_markets()
    return markets_payload()


@app.post("/keyword-research", dependencies=[Depends(admin_only)])
async def keyword_research(request: KeywordResearchRequest):
    """Volume and difficulty for a list of phrases, for planning work.

    Separate from an audit: this answers "is this phrase worth going after",
    which is the question before "does a model name us for it".
    """
    seen, keywords = set(), []
    for k in request.keywords:
        k = (k or "").strip()
        low = k.lower()
        if k and low not in seen:
            seen.add(low)
            keywords.append(k)
    if not keywords:
        return {"error": "no keywords"}
    if not KEYWORD_VOLUME_ENABLED:
        return {"error": "keyword data is switched off",
                "detail": "Set KEYWORD_VOLUME_ENABLED and the DataForSEO credentials."}

    too_long = [k for k in keywords if not keyword_eligible(k)]
    askable = [k for k in keywords if keyword_eligible(k)]

    # Two endpoints, two prices, run together.
    volumes, difficulty = await asyncio.gather(
        keyword_volumes(askable, request.country),
        keyword_difficulty(askable, request.country),
    )

    rows = []
    for k in keywords:
        low = k.strip().lower()
        v = volumes.get(low) or {}
        rows.append({
            "keyword": k,
            "search_volume": v.get("search_volume"),
            "keyword_difficulty": difficulty.get(low),
            "cpc": v.get("cpc"),
            # Advertiser competition, kept under its own name so it is never
            # read as ranking difficulty.
            "ad_competition": v.get("competition"),
            "too_long": k in too_long,
        })
    rows.sort(key=lambda r: (r["search_volume"] is None, -(r["search_volume"] or 0)))
    return {"results": rows,
            "country": (request.country or "US").upper(),
            "error": dataforseo_locked()}


class PageCheckRequest(BaseModel):
    # The page to check. Not the domain: a loyalty product competes as a page.
    website: str
    brand: str
    # Words a buyer uses for the category. Falls back to splitting `category`.
    category: str = ""
    category_terms: list[str] = []
    competitors: list[Competitor] = []
    # The prompts the brand was NOT named in, with their type. This is what
    # turns generic advice into "add these four questions": the FAQ we propose
    # is built from questions the brand actually lost, not invented ones.
    missed_prompts: list[dict] = []
    # {model: {named, answers}} from the audit this check was opened from.
    # Optional: a page check can be run without an audit behind it, and every
    # check still works — the per-model lines are simply left unsaid.
    model_results: dict = {}


def _origin_and_path(url: str) -> tuple[str, str]:
    if not url.startswith("http"):
        url = "https://" + url
    m = re.match(r"(https?://[^/]+)(/.*)?$", url)
    if not m:
        return url.rstrip("/"), "/"
    return m.group(1), (m.group(2) or "/")


def _terms_for(req: "PageCheckRequest") -> list[str]:
    if req.category_terms:
        return [t.strip() for t in req.category_terms if t.strip()]
    cat = (req.category or "").strip()
    return [cat] if cat else []


async def _rival_profile(client, name: str, url: str, terms: list[str]) -> dict:
    facts, reason = await fetch_page_facts(client, url if url.startswith("http") else "https://" + url)
    if not facts:
        return {"name": name, "url": url, "unreadable": reason,
                "placement": {}, "questions": [], "has_faq_schema": False,
                "names_ai_crawlers": False}
    origin, path = _origin_and_path(url)
    robots, _ = await fetch_robots(client, origin)
    named = any(a.lower() in robots.get("agents", {}) for a in AI_CRAWLER_FLAT)
    return {"name": name, "url": url, "unreadable": "",
            "placement": term_placement(facts, terms),
            "questions": facts.questions(),
            "has_faq_schema": facts.has_faq_schema(),
            "names_ai_crawlers": named}


@app.post("/page-check", dependencies=[Depends(caller)])
async def page_check(request: PageCheckRequest):
    """Why the models do not name this page, and the exact change to make.

    Deliberately separate from /audit: it is far cheaper, and it is meant to be
    re-run after a fix. Re-running it is how a before-and-after gets measured
    without paying for a whole audit again.
    """
    terms = _terms_for(request)
    if not terms:
        return {"error": "no category to check against",
                "detail": "Pass category or category_terms — without them there is "
                          "nothing to look for on the page."}
    if not request.website.strip():
        return {"error": "no page to check"}

    url = request.website.strip()
    if not url.startswith("http"):
        url = "https://" + url
    origin, path = _origin_and_path(url)

    async with httpx.AsyncClient() as client:
        facts, reason = await fetch_page_facts(client, url)
        if not facts:
            return {"error": "could not read the page", "detail": reason, "url": url}

        robots, robots_reason = await fetch_robots(client, origin)

        # A page with no server-rendered text makes checks 1 and 2 measure
        # nothing, so they are not reported alongside it.
        #
        # The indexing check is the exception and runs anyway: a meta robots
        # tag and a canonical sit in <head>, which an empty-bodied SPA still
        # serves. Holding back a noindex until the rendering is fixed would be
        # hiding the shorter problem behind the longer one.
        gate = check_js_rendered(facts, request.model_results)
        if gate:
            indexable = check_indexable(facts, url)
            return {"url": url, "brand": request.brand, "terms": terms,
                    "blocked_by": gate["id"],
                    "findings": [gate] + ([indexable] if indexable else []),
                    "competitors": [], "robots_note": robots_reason}

        rivals = []
        for c in request.competitors[:5]:
            if c.website and c.website.strip():
                rivals.append(await _rival_profile(client, c.name, c.website.strip(), terms))

    readable = [r for r in rivals if not r["unreadable"]]
    place = term_placement(facts, terms)
    missed = [m for m in request.missed_prompts if m.get("text")]

    findings = [f for f in (
        check_self_declaration(place, readable, request.brand, terms, missed),
        check_question_content(facts, readable, missed),
        check_ai_crawlers(robots, path, readable, request.model_results),
        check_indexable(facts, url),
    ) if f]
    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: order.get(f["severity"], 3))

    return {
        "url": url,
        "brand": request.brand,
        "terms": terms,
        "page": {"title": facts.title, "h1": facts.h1(),
                 "meta_description": facts.meta_description,
                 "canonical": facts.canonical,
                 "meta_robots": facts.meta_robots,
                 "x_robots_tag": facts.x_robots_tag,
                 "final_url": facts.final_url,
                 "questions": facts.questions(),
                 "schema_types": facts.schema_types(),
                 "body_chars": len(facts.body_text())},
        "placement": place,
        "robots": {"sitemaps": robots.get("sitemaps", []),
                   "named_ai_agents": [a for a in AI_CRAWLER_FLAT
                                       if a.lower() in robots.get("agents", {})],
                   "note": robots_reason},
        "findings": findings,
        "competitors": [{"name": r["name"], "url": r["url"], "unreadable": r["unreadable"],
                         "in_title": r["placement"].get("in_title", False),
                         "in_h1": r["placement"].get("in_h1", False),
                         "in_meta_description": r["placement"].get("in_meta_description", False),
                         "questions": len(r["questions"]),
                         "has_faq_schema": r["has_faq_schema"],
                         "names_ai_crawlers": r["names_ai_crawlers"]} for r in rivals],
    }


PAGE_TITLE_LIMIT = 90


def _page_title(raw: str) -> str:
    """The <title> of a fetched page, for showing instead of its URL.

    A McKinsey address is 120 characters of slug and tracking parameters, which
    tells a reader nothing about what is on the page. The title does.

    Entities are unescaped because titles are full of &amp; and &#8212;, and
    whitespace is collapsed because plenty of them are indented across three
    lines in the source.
    """
    m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
    if not m:
        return ""
    t = re.sub(r"\s+", " ", unescape(m.group(1))).strip()
    return t[:PAGE_TITLE_LIMIT].rstrip() + "…" if len(t) > PAGE_TITLE_LIMIT else t


async def _fetch_page_text(client, url: str) -> tuple[str, str, str, str]:
    """Return (text, reason, title, declared_kind).

    Exactly one of text and reason is non-empty. The reason is written for
    whoever reads the report, not for a log file: "we could not check this" is
    only useful if it also says why.

    declared_kind is what the page claims to be in its own markup, and is
    empty whenever it claims nothing.
    """
    try:
        r = await client.get(url, follow_redirects=True, timeout=SOURCE_CHECK_TIMEOUT,
                             headers={"User-Agent": SOURCE_BROWSER_UA})
    except httpx.TimeoutException:
        return "", f"took longer than {SOURCE_CHECK_TIMEOUT}s to respond", "", ""
    except httpx.ConnectError:
        return "", "could not connect - domain may be dead or blocking us", "", ""
    except Exception as exc:
        return "", f"fetch failed ({type(exc).__name__})", "", ""

    if r.status_code != 200:
        return "", _reason_for_status(r.status_code), "", ""

    ctype = r.headers.get("content-type", "").split(";")[0].strip()
    if ctype and "html" not in ctype:
        return "", f"not a web page (content type: {ctype})", "", ""

    title = _page_title(r.text)

    parser = _PageText()
    try:
        parser.feed(r.text)
    except Exception:
        return "", "page markup could not be parsed", "", ""

    text = parser.text()
    if len(text) < 400:
        # The title still goes back: the page was reachable, and its name is
        # worth more on screen than its slug even when the body is unreadable.
        return "", (f"only {len(text)} characters of text - the content is most likely "
                    "rendered by JavaScript, which we cannot read"), title, _declared_kind(r.text)
    return text, "", title, _declared_kind(r.text)


# What the page says it is, in its own schema.org markup.
#
# The alternative was guessing a news site from its domain, which means keeping
# a list of publications and being wrong about every one not on it — and wrong
# silently, filing a trade magazine under "everything else". A page that
# declares NewsArticle is making that claim itself, for Google's benefit, and
# has no reason to lie about it.
#
# Empty when the page declares nothing, which is common. The caller falls back
# to reading the host and the title, so this sharpens the answer where it
# exists rather than being the only way to one.
_SCHEMA_KINDS = [
    (("newsarticle", "blogposting", "article", "reportagenewsarticle"), "article"),
    (("itemlist",), "list"),
    (("videoobject",), "video"),
    (("discussionforumposting", "socialmediaposting", "question", "answer"), "discussion"),
    (("faqpage",), "faq"),
    (("product", "offer", "localbusiness", "store", "organization"), "listing"),
]


def _declared_kind(html: str) -> str:
    types = {m.group(1).lower() for m in re.finditer(r'"@type"\s*:\s*"([^"]+)"', html or "")}
    if not types:
        return ""
    # Ordered, not scored: a page is often several of these at once — an
    # article on a site that also declares its Organization — and the list runs
    # most specific first so the outer wrapper does not win.
    for names, kind in _SCHEMA_KINDS:
        if types.intersection(names):
            return kind
    return ""

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
REDDIT_COMMENT_LIMIT = int(os.getenv("REDDIT_COMMENT_LIMIT", "60"))


def _is_reddit(url: str) -> bool:
    return urlparse(url).netloc.lower().endswith("reddit.com")


def _is_youtube(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host.endswith("youtube.com") or host.endswith("youtu.be")


def _youtube_video_id(url: str) -> str:
    p = urlparse(url)
    if p.netloc.lower().endswith("youtu.be"):
        return p.path.lstrip("/").split("/")[0]
    if "/shorts/" in p.path or "/embed/" in p.path:
        return p.path.rstrip("/").split("/")[-1]
    return (parse_qs(p.query).get("v") or [""])[0]


def _walk_reddit_comments(node, out: list, budget: list) -> None:
    if budget[0] <= 0 or not isinstance(node, dict):
        return
    data = node.get("data", {})
    body = data.get("body")
    if isinstance(body, str) and body.strip():
        out.append(body)
        budget[0] -= 1
    replies = data.get("replies")
    if isinstance(replies, dict):
        for child in replies.get("data", {}).get("children", []):
            _walk_reddit_comments(child, out, budget)
    for child in data.get("children", []) or []:
        _walk_reddit_comments(child, out, budget)

REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")

# Tokens last an hour. Cached so a 20-URL check authenticates once, not 20 times.
_reddit_token = {"value": "", "expires": 0.0}


async def _reddit_token_get(client) -> tuple[str, str]:
    """Return (token, reason).

    An empty token with an empty reason means we are running anonymously on
    purpose - no credentials configured yet - rather than failing.
    """
    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        return "", ""

    if _reddit_token["value"] and time.time() < _reddit_token["expires"]:
        return _reddit_token["value"], ""

    try:
        r = await client.post(
            "https://www.reddit.com/api/v1/access_token",
            data={"grant_type": "client_credentials"},
            auth=(REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET),
            headers={"User-Agent": "nominor/1.0 (source gap checker)"},
            timeout=SOURCE_CHECK_TIMEOUT,
        )
    except Exception as exc:
        return "", f"reddit auth failed ({type(exc).__name__})"

    if r.status_code != 200:
        return "", f"reddit auth returned {r.status_code} - check the client id and secret"

    data = r.json()
    token = data.get("access_token", "")
    if not token:
        return "", "reddit auth returned no token"

    # Refresh a minute early so no request fires on a just-expired token.
    _reddit_token["value"] = token
    _reddit_token["expires"] = time.time() + int(data.get("expires_in", 3600)) - 60
    return token, ""


def _reddit_json_url(url: str, authed: bool) -> str:
    """Authenticated requests must go to oauth.reddit.com. Anonymous ones have
    a slightly better chance on old.reddit.com."""
    clean = url.split("?")[0].rstrip("/")
    if authed:
        for host in ("://www.reddit.com", "://old.reddit.com", "://reddit.com"):
            clean = clean.replace(host, "://oauth.reddit.com")
    else:
        clean = clean.replace("://www.reddit.com", "://old.reddit.com")
        clean = clean.replace("://reddit.com", "://old.reddit.com")
    return clean + ".json"
async def _fetch_reddit(client, url: str) -> tuple[str, str, str]:
    token, auth_reason = await _reddit_token_get(client)
    if auth_reason:
        return "", "", auth_reason

    headers = {"User-Agent": "nominor/1.0 (source gap checker)"}
    if token:
        headers["Authorization"] = f"bearer {token}"

    try:
        r = await client.get(_reddit_json_url(url, bool(token)),
                             timeout=SOURCE_CHECK_TIMEOUT,
                             headers=headers, follow_redirects=True)
    except Exception as exc:
        return "", "", f"reddit fetch failed ({type(exc).__name__})"
    if r.status_code == 403 and not token:
        return "", "", ("reddit blocked the request - add REDDIT_CLIENT_ID and "
                        "REDDIT_CLIENT_SECRET in Railway to read it")
    if r.status_code != 200:
        return "", "", f"reddit returned {r.status_code}"
    try:
        data = r.json()
    except Exception:
        # Reddit answers 200 with an HTML "Blocked" page rather than an error,
        # so a JSON parse failure here almost always means we were blocked.
        return "", "", ("reddit blocked the request - add REDDIT_CLIENT_ID and "
                        "REDDIT_CLIENT_SECRET in Railway to read it")
    if not isinstance(data, list) or not data:
        return "", "", "reddit response had no thread data"

    post_parts = []
    for child in data[0].get("data", {}).get("children", []):
        d = child.get("data", {})
        for field in ("title", "selftext"):
            v = d.get(field)
            if isinstance(v, str) and v.strip():
                post_parts.append(v)

    comments = []
    if len(data) > 1:
        _walk_reddit_comments(data[1], comments, [REDDIT_COMMENT_LIMIT])

    return " ".join(post_parts), " ".join(comments), ""


async def _fetch_youtube(client, url: str) -> tuple[str, str]:
    if not YOUTUBE_API_KEY:
        return "", "no YouTube API key configured"
    vid = _youtube_video_id(url)
    if not vid:
        return "", "could not read a video id from this link"
    try:
        r = await client.get("https://www.googleapis.com/youtube/v3/videos",
                             params={"part": "snippet", "id": vid, "key": YOUTUBE_API_KEY},
                             timeout=SOURCE_CHECK_TIMEOUT)
    except Exception as exc:
        return "", f"YouTube API request failed ({type(exc).__name__})"
    if r.status_code == 403:
        return "", "YouTube API refused the key (quota or restrictions)"
    if r.status_code != 200:
        return "", f"YouTube API returned {r.status_code}"
    items = r.json().get("items", [])
    if not items:
        return "", "video not found or private"
    sn = items[0].get("snippet", {})
    return f"{sn.get('title','')} {sn.get('description','')}".strip(), ""
def _name_in_text(text: str, name: str) -> bool:
    """Same rule as the audit uses, so a page and an answer are judged alike."""
    return brand_in_text(text, name)


class SourceGapRequest(BaseModel):
    urls: list[str]
    brand: str
    competitors: list[str] = []
    brand_domain: str = ""


@app.post("/source-gap", dependencies=[Depends(caller)])
async def source_gap(request: SourceGapRequest):
    urls = [u for u in dict.fromkeys(request.urls) if u.startswith("http")][:25]
    if not urls:
        return {"results": [], "summary": {"absent": 0, "present": 0, "unreadable": 0}}

    sem = asyncio.Semaphore(SOURCE_CHECK_CONCURRENCY)

    async with httpx.AsyncClient() as client:
        async def one(url: str) -> dict:
            comment_text = ""
            # Declared up front because only the plain-page branch produces one;
            # Reddit and YouTube go through their own fetchers.
            page_title = ""
            # Those two need no markup to be classified — the host says what
            # they are, and saying it here keeps the frontend from having to
            # special-case them a second time.
            declared = ""
            async with sem:
                if _is_reddit(url):
                    text, comment_text, reason = await _fetch_reddit(client, url)
                    declared = "discussion"
                elif _is_youtube(url):
                    text, reason = await _fetch_youtube(client, url)
                    declared = "video"
                else:
                    text, reason, page_title, declared = await _fetch_page_text(client, url)

            domain = re.sub(r"^www\.", "", re.sub(r"https?://", "", url).split("/")[0])
            # The title travels with every verdict, including the failures: a
            # page can be reachable and still unreadable, and its name is worth
            # more on screen than 120 characters of slug either way.
            base = {"url": url, "domain": domain, "title": page_title,
                    "declared_kind": declared}

            if reason:
                return {**base, "status": "unreadable", "reason": reason,
                        "competitors_on_page": []}

            found = [c for c in request.competitors if _name_in_text(text, c)]
            you_here = _name_in_text(text, request.brand)
            if not you_here and request.brand_domain:
                you_here = request.brand_domain.lower() in text.lower()

            return {**base,
                    "status": "present" if you_here else "absent",
                    "reason": "",
                    "competitors_on_page": found}

        results = await asyncio.gather(*[one(u) for u in urls])

    # Genuine gaps first, then pages where you appear but the model ignored you,
    # then the ones we could not read at all.
    order = {"absent": 0, "present": 1, "unreadable": 2}
    results = sorted(results, key=lambda r: (order[r["status"]],
                                             -len(r["competitors_on_page"])))

    summary = {k: sum(1 for r in results if r["status"] == k)
               for k in ("absent", "present", "unreadable")}
    return {"results": results, "summary": summary}
@app.get("/health-models", dependencies=[Depends(caller)])
async def health_models():
    """Quick check of which AI models actually respond. Use this to tell a real
    'low visibility' result apart from 'the model never answered'."""
    MODEL_ERRORS.clear()
    MODEL_ABSENT.clear()
    MODEL_FAILURES.clear()
    probe = "What is the best project management software? Name two tools."
    # Every registered model, including the ones switched off — a disabled model
    # reporting "disabled" here is the answer the endpoint exists to give.
    texts = await asyncio.gather(*[ASK[m](probe, "") for m in ALL_MODELS])
    return {
        m: {
            "ok": bool(text),
            "enabled": MODEL_SWITCHES[m](),
            "chars": len(text),
            "model": MODEL_VERSIONS[m](),
            "urls_found": len(split_sources(text)[1]),
            "error": MODEL_ERRORS.get(m),
        }
        for m, text in zip(ALL_MODELS, texts)
    }

@app.get("/")
def root():
    # Open on purpose: a health check that needs a token is not a health check.
    # Reporting whether the door is locked saves guessing after a deploy.
    return {"status": "Nominor API is running", "auth_required": REQUIRE_AUTH}
