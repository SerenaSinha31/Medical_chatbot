"""Download open-access medical reference documents from WHO, MedlinePlus, PMC, and ICMR.

Uses only Python stdlib (urllib, xml, html.parser, json) and saves real content
to medical-chatbot-main/data/sources/{who,medlineplus,pmc,icmr}/ without fabricating
any fallback text.
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCES_DIR = BASE_DIR / "data" / "sources"
USER_AGENT = "MediBot-EvidenceLens/1.0 (+https://github.com/medical-chatbot; educational-research)"
TIMEOUT_SEC = 25
MAX_PDF_BYTES = 10 * 1024 * 1024


def _http_get(url: str, accept: str = "text/html,application/json,application/xml,*/*") -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
        return resp.read()


class _StructuredHTMLToMarkdown(HTMLParser):
    """Extract readable headings, paragraphs, and list items from an HTML document."""

    _SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_block = False
        self._block_prefix = ""
        self._buf: list[str] = []
        self.blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in {"h1", "h2", "h3", "h4"}:
            self._flush()
            level = int(t[1])
            self._in_block = True
            self._block_prefix = "#" * level + " "
        elif t == "p":
            self._flush()
            self._in_block = True
            self._block_prefix = ""
        elif t == "li":
            self._flush()
            self._in_block = True
            self._block_prefix = "- "

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in {"h1", "h2", "h3", "h4", "p", "li"}:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not self._in_block:
            return
        self._buf.append(data)

    def _flush(self) -> None:
        if not self._in_block:
            self._buf.clear()
            return
        text = re.sub(r"\s+", " ", html.unescape("".join(self._buf))).strip()
        if len(text) >= 15 or self._block_prefix.startswith("#"):
            if text:
                self.blocks.append(f"{self._block_prefix}{text}")
        self._buf.clear()
        self._in_block = False
        self._block_prefix = ""

    def markdown(self) -> str:
        self._flush()
        return "\n\n".join(self.blocks)


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<(br|p|li|div|tr)[^>]*>", "\n", raw_html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_medlineplus() -> tuple[list[Path], list[str]]:
    """Fetch public-domain MedlinePlus Health Topics via official NLM Web Service API."""
    out_dir = SOURCES_DIR / "medlineplus"
    out_dir.mkdir(parents=True, exist_ok=True)
    topics = [
        "diabetes",
        "high blood pressure",
        "asthma",
        "thyroid diseases",
        "pneumonia",
        "anemia",
        "migraine",
        "heart attack",
        "tuberculosis",
        "depression",
        "chest pain",
        "gerd",
        "stroke",
        "shortness of breath",
        "abdominal pain",
        "headache",
        "fever",
        "dizziness and vertigo",
        "sprains and strains",
        "cough",
        "healthy sleep",
        "insomnia",
        "stress",
        "anxiety",
        "nutrition",
        "exercise and physical fitness",
    ]
    saved: list[Path] = []
    errors: list[str] = []

    for term in topics:
        slug = re.sub(r"[^a-z0-9]+", "_", term.lower()).strip("_")
        url = (
            "https://wsearch.nlm.nih.gov/ws/query?db=healthTopics&"
            + urllib.parse.urlencode({"term": term, "retmax": 1})
        )
        try:
            raw = _http_get(url, accept="application/xml,text/xml,*/*")
            root = ET.fromstring(raw)
            doc_el = root.find(".//document")
            if doc_el is None:
                errors.append(f"MedlinePlus '{term}': no document element returned")
                continue

            topic_url = doc_el.attrib.get("url", "https://medlineplus.gov")
            fields: dict[str, list[str]] = {}
            for content_el in doc_el.findall("content"):
                name = content_el.attrib.get("name", "")
                val = "".join(content_el.itertext()).strip()
                if name and val:
                    fields.setdefault(name, []).append(_strip_html(val))

            title = (fields.get("title") or [term.title()])[0]
            summary = "\n\n".join(fields.get("FullSummary") or [])
            alt_names = ", ".join(fields.get("altTitle") or [])
            if not summary:
                errors.append(f"MedlinePlus '{term}': empty FullSummary")
                continue

            lines = [f"# {title}", "", f"Source: {topic_url}", "Licence: Public Domain (NLM/NIH)", ""]
            if alt_names:
                lines.extend(["## Also Called", alt_names, ""])
            lines.extend(["## Overview", summary, ""])

            out_path = out_dir / f"{slug}.md"
            out_path.write_text("\n".join(lines), encoding="utf-8")
            saved.append(out_path)
            time.sleep(0.2)
        except Exception as exc:
            errors.append(f"MedlinePlus '{term}': {exc}")

    return saved, errors


def fetch_who() -> tuple[list[Path], list[str]]:
    """Fetch official WHO Fact Sheets from who.int/news-room/fact-sheets/detail/<slug>."""
    out_dir = SOURCES_DIR / "who"
    out_dir.mkdir(parents=True, exist_ok=True)
    slugs = [
        "hypertension",
        "diabetes",
        "asthma",
        "tuberculosis",
        "pneumonia-in-children",
        "anaemia",
        "cardiovascular-diseases-(cvds)",
        "suicide",
    ]
    saved: list[Path] = []
    errors: list[str] = []

    for slug in slugs:
        url = f"https://www.who.int/news-room/fact-sheets/detail/{urllib.parse.quote(slug)}"
        safe_name = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")
        try:
            raw_html = _http_get(url).decode("utf-8", errors="ignore")
            parser = _StructuredHTMLToMarkdown()
            parser.feed(raw_html)
            md_body = parser.markdown()
            if len(md_body) < 400:
                errors.append(f"WHO '{slug}': extracted body too short ({len(md_body)} chars)")
                continue

            title_match = re.search(r"<h1[^>]*>(.*?)</h1>", raw_html, flags=re.IGNORECASE | re.DOTALL)
            title = _strip_html(title_match.group(1)) if title_match else slug.replace("-", " ").title()
            content = (
                f"# WHO Fact Sheet: {title}\n\n"
                f"Source: {url}\n"
                f"Licence: CC BY-NC-SA 3.0 IGO\n\n"
                f"{md_body}\n"
            )
            out_path = out_dir / f"{safe_name}.md"
            out_path.write_text(content, encoding="utf-8")
            saved.append(out_path)
            time.sleep(0.3)
        except Exception as exc:
            errors.append(f"WHO '{slug}': {exc}")

    return saved, errors


def fetch_pmc() -> tuple[list[Path], list[str]]:
    """Fetch CC BY Open Access review articles from PMC via NCBI E-utilities efetch XML."""
    out_dir = SOURCES_DIR / "pmc"
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = [
        ("type2_diabetes", '"type 2 diabetes"[Title] AND management[Title] AND open access[filter] AND "cc by"[license]'),
        ("hypertension", 'hypertension[Title] AND guidelines[Title] AND open access[filter] AND "cc by"[license]'),
        ("asthma", 'asthma[Title] AND management[Title] AND open access[filter] AND "cc by"[license]'),
        ("hypothyroidism", 'hypothyroidism[Title] AND review[Title] AND open access[filter] AND "cc by"[license]'),
        ("pneumonia", '"community-acquired pneumonia"[Title] AND open access[filter] AND "cc by"[license]'),
    ]
    saved: list[Path] = []
    errors: list[str] = []
    seen_pmcids: set[str] = set()

    for label, term in queries:
        esearch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "pmc", "retmode": "json", "retmax": 2, "term": term})
        )
        try:
            search_data = json.loads(_http_get(esearch_url, accept="application/json").decode("utf-8"))
            id_list = search_data.get("esearchresult", {}).get("idlist", [])
            if not id_list:
                errors.append(f"PMC '{label}': no open-access CC BY results")
                continue

            for numeric_id in id_list:
                pmcid = f"PMC{numeric_id}" if not str(numeric_id).startswith("PMC") else str(numeric_id)
                if pmcid in seen_pmcids:
                    continue
                time.sleep(0.5)
                efetch_url = (
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
                    + urllib.parse.urlencode({"db": "pmc", "id": str(numeric_id), "retmode": "xml"})
                )
                try:
                    xml_bytes = _http_get(efetch_url, accept="application/xml,text/xml,*/*")
                    root = ET.fromstring(xml_bytes)
                except Exception as exc:
                    errors.append(f"PMC {pmcid} efetch: {exc}")
                    continue

                title_el = root.find(".//article-title")
                title = "".join(title_el.itertext()).strip() if title_el is not None else f"PMC Review ({pmcid})"
                title = re.sub(r"\s+", " ", title)

                sections: list[tuple[str, list[str]]] = []
                abstract_paras = [
                    re.sub(r"\s+", " ", "".join(p.itertext())).strip()
                    for p in root.findall(".//abstract//p")
                ]
                abstract_paras = [p for p in abstract_paras if len(p) >= 40]
                if abstract_paras:
                    sections.append(("Abstract", abstract_paras[:6]))

                for sec in root.findall(".//body/sec")[:10]:
                    sec_title_el = sec.find("title")
                    sec_title = (
                        re.sub(r"\s+", " ", "".join(sec_title_el.itertext())).strip()
                        if sec_title_el is not None
                        else "Section"
                    )
                    if sec_title.lower() in {"references", "acknowledgments", "acknowledgements", "funding"}:
                        continue
                    paras = [
                        re.sub(r"\s+", " ", "".join(p.itertext())).strip()
                        for p in sec.findall(".//p")
                    ]
                    paras = [p for p in paras if len(p) >= 40][:6]
                    if paras:
                        sections.append((sec_title, paras))

                if not sections:
                    errors.append(f"PMC {pmcid}: no extractable abstract/body XML sections")
                    continue

                seen_pmcids.add(pmcid)
                article_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
                lines = [
                    f"# {title}",
                    "",
                    f"PMCID: {pmcid}",
                    f"URL: {article_url}",
                    "Licence: CC BY 4.0 (PMC Open Access)",
                    "",
                ]
                for sec_name, sec_texts in sections:
                    lines.append(f"## {sec_name}")
                    lines.extend(sec_texts)
                    lines.append("")

                out_path = out_dir / f"{label}_{pmcid}.md"
                out_path.write_text("\n\n".join(lines), encoding="utf-8")
                saved.append(out_path)
                time.sleep(0.5)
                break
        except Exception as exc:
            errors.append(f"PMC '{label}': {exc}")

    return saved, errors


def fetch_icmr() -> tuple[list[Path], list[str]]:
    """Attempt to discover and download official ICMR STW PDFs from stw.icmr.org.in."""
    out_dir = SOURCES_DIR / "icmr"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    errors: list[str] = []

    candidate_pages = ["https://stw.icmr.org.in/", "https://www.icmr.gov.in/standard-treatment-workflows"]
    pdf_urls: list[str] = []

    for page_url in candidate_pages:
        try:
            body = _http_get(page_url).decode("utf-8", errors="ignore")
            for href in re.findall(r'href=["\']([^"\']+\.pdf[^"\']*)["\']', body, flags=re.IGNORECASE):
                full_url = urllib.parse.urljoin(page_url, href)
                if full_url not in pdf_urls:
                    pdf_urls.append(full_url)
        except Exception as exc:
            errors.append(f"ICMR page '{page_url}': {exc}")

    if not pdf_urls:
        errors.append(
            "ICMR: No static PDF links discovered on stw.icmr.org.in / icmr.gov.in "
            "(portal may require interactive browser download into data/sources/icmr/)."
        )
        return saved, errors

    keywords = ("diabetes", "hypertension", "asthma", "thyroid", "pneumonia", "anaemia", "anemia", "stw", "workflow", "guideline")
    prioritized = [u for u in pdf_urls if any(k in u.lower() for k in keywords)][:6]
    if not prioritized:
        errors.append(
            "ICMR: No clinical STW/guideline PDF links found on static HTML "
            "(download STW PDFs from https://stw.icmr.org.in into data/sources/icmr/)."
        )
        return saved, errors

    for pdf_url in prioritized:
        fname = Path(urllib.parse.urlparse(pdf_url).path).name or "icmr_stw.pdf"
        fname = re.sub(r"[^a-zA-Z0-9._-]+", "_", fname)
        try:
            data = _http_get(pdf_url, accept="application/pdf,*/*")
            if not data.startswith(b"%PDF") or len(data) > MAX_PDF_BYTES:
                errors.append(f"ICMR '{pdf_url}': invalid PDF or exceeds 10 MB")
                continue
            out_path = out_dir / fname
            out_path.write_bytes(data)
            saved.append(out_path)
            time.sleep(0.3)
        except Exception as exc:
            errors.append(f"ICMR '{pdf_url}': {exc}")

    return saved, errors


def main() -> int:
    print("Downloading open-access medical sources into", SOURCES_DIR)
    all_saved: list[Path] = []
    all_errors: list[str] = []

    for name, fn in (
        ("MedlinePlus", fetch_medlineplus),
        ("WHO", fetch_who),
        ("PMC", fetch_pmc),
        ("ICMR", fetch_icmr),
    ):
        saved, errors = fn()
        all_saved.extend(saved)
        all_errors.extend(errors)
        print(f"  [{name}] downloaded={len(saved)} skipped/errors={len(errors)}")

    if all_errors:
        print("\nNotes / Skipped URLs:")
        for err in all_errors:
            print("  -", err)

    print(f"\nTotal files downloaded: {len(all_saved)}")
    return 0 if all_saved else 1


if __name__ == "__main__":
    sys.exit(main())
