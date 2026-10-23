from urllib.parse import urlparse
from bs4 import BeautifulSoup

SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}


def _host(u):
    return (urlparse(u).hostname or "").lower().removeprefix("www.")


def _site(h):
    # "en.wikipedia.org" -> "wikipedia.org", "a.b.co.uk" -> "b.co.uk"
    p = h.split(".")
    if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SECOND_LEVEL:
        return ".".join(p[-3:])
    return ".".join(p[-2:])


def _is_abs(u):
    return u.lower().startswith(("http://", "https://", "//"))


def extract_html_features(html, page_url):
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text(" ").lower()
    me = _site(_host(page_url))

    self_ref = empty_ref = ext_ref = social = 0
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        low = href.lower()
        if href in ("", "#") or low.startswith("javascript:"):
            empty_ref += 1
            continue
        if _is_abs(href) and _site(_host(href)) != me:
            ext_ref += 1
        else:
            self_ref += 1
        if any(s in low for s in ("facebook.", "twitter.", "instagram.",
                                  "linkedin.", "youtube.", "x.com")):
            social = 1

    ext_form = 0
    for f in soup.find_all("form"):
        action = (f.get("action") or "").strip()
        if _is_abs(action) and _site(_host(action)) != me:
            ext_form = 1

    meta_names = {(m.get("name") or "").lower() for m in soup.find_all("meta")}
    refresh = sum(1 for m in soup.find_all("meta")
                  if (m.get("http-equiv") or "").lower() == "refresh")

    return {
        "HtmlLength": len(html),
        "TextLength": len(text),
        "HasTitle": int(bool(soup.title and soup.title.string)),
        "HasFavicon": int(any("icon" in " ".join(l.get("rel") or []).lower()
                              for l in soup.find_all("link"))),
        "HasDescription": int("description" in meta_names),
        "Robots": int("robots" in meta_names),
        "IsResponsive": int("viewport" in meta_names),
        "HasExternalFormSubmit": ext_form,
        "HasSubmitButton": int(bool(soup.select(
            "input[type=submit], button[type=submit], button"))),
        "HasHiddenFields": int(bool(soup.select("input[type=hidden]"))),
        "HasPasswordField": int(bool(soup.select("input[type=password]"))),
        "NoOfPopup": html.count("window.open"),
        "NoOfiFrame": len(soup.find_all("iframe")),
        "NoOfURLRedirect": refresh,
        "NoOfImage": len(soup.find_all("img")),
        "NoOfCSS": sum(1 for l in soup.find_all("link")
                       if "stylesheet" in " ".join(l.get("rel") or [])),
        "NoOfJS": len(soup.find_all("script")),
        "NoOfSelfRef": self_ref,
        "NoOfEmptyRef": empty_ref,
        "NoOfExternalRef": ext_ref,
        "Bank": int("bank" in text),
        "Pay": int("pay" in text),
        "Crypto": int("crypto" in text or "bitcoin" in text),
        "HasSocialNet": social,
        "HasCopyrightInfo": int("©" in text or "copyright" in text),
    }