"""
Layer 1 – Data Ingestion: PubMed / NCBI E-utilities client.
Fetches abstracts, titles, authors, and MeSH terms for drug-related literature.
No API key required for ≤3 requests/second (NCBI rate limit).
For higher throughput, set NCBI_API_KEY in .env (10 req/s).

E-utilities docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
"""
import asyncio
import xml.etree.ElementTree as ET
from typing import Optional
from dataclasses import dataclass, field

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

EUTILS_BASE  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_DB   = "pubmed"
MAX_ABSTRACT = 500    # chars to store per abstract (RAG chunk size)


@dataclass
class PubMedArticle:
    pmid:        str
    title:       str
    abstract:    str
    authors:     list[str]       = field(default_factory=list)
    journal:     str             = ""
    year:        Optional[int]   = None
    doi:         Optional[str]   = None
    mesh_terms:  list[str]       = field(default_factory=list)
    keywords:    list[str]       = field(default_factory=list)
    url:         str             = ""

    def to_rag_text(self) -> str:
        """Format article as a single text chunk for embedding."""
        parts = [f"Title: {self.title}"]
        if self.abstract:
            parts.append(f"Abstract: {self.abstract[:MAX_ABSTRACT]}")
        if self.mesh_terms:
            parts.append(f"MeSH: {', '.join(self.mesh_terms[:8])}")
        if self.year:
            parts.append(f"Year: {self.year}")
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "pmid":       self.pmid,
            "title":      self.title,
            "abstract":   self.abstract,
            "authors":    self.authors,
            "journal":    self.journal,
            "year":       self.year,
            "doi":        self.doi,
            "mesh_terms": self.mesh_terms,
            "url":        self.url,
        }


class PubMedClient:
    """
    Async PubMed client using NCBI E-utilities.
    Two-step: esearch (get PMIDs) → efetch (get full records).
    """

    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.client  = httpx.AsyncClient(timeout=30.0)
        self._params = {"tool": "quantum_drug_discovery", "email": "research@qdd.ai"}
        if api_key:
            self._params["api_key"] = api_key

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def search(
        self,
        query:    str,
        max_results: int = 20,
        date_range:  str = None,    # e.g. "2020/01/01:2024/12/31"
        sort:        str = "relevance",
    ) -> list[str]:
        """
        Search PubMed and return a list of PMIDs.
        query: standard PubMed query (e.g. "COX-2 inhibitor drug discovery")
        """
        try:
            params = {
                **self._params,
                "db":       DEFAULT_DB,
                "term":     query,
                "retmax":   max_results,
                "sort":     sort,
                "retmode":  "json",
            }
            if date_range:
                params["datetype"] = "pdat"
                params["mindate"], params["maxdate"] = date_range.split(":")

            resp = await self.client.get(f"{EUTILS_BASE}/esearch.fcgi", params=params)
            resp.raise_for_status()
            data  = resp.json()
            pmids = data.get("esearchresult", {}).get("idlist", [])
            logger.info(f"PubMed search '{query}': {len(pmids)} results")
            return pmids
        except Exception as e:
            logger.error(f"PubMed search error: {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def fetch_articles(self, pmids: list[str]) -> list[PubMedArticle]:
        """Fetch full article records for a list of PMIDs."""
        if not pmids:
            return []
        try:
            params = {
                **self._params,
                "db":      DEFAULT_DB,
                "id":      ",".join(pmids),
                "rettype": "xml",
                "retmode": "xml",
            }
            resp = await self.client.get(f"{EUTILS_BASE}/efetch.fcgi", params=params)
            resp.raise_for_status()
            return self._parse_xml(resp.text)
        except Exception as e:
            logger.error(f"PubMed fetch error: {e}")
            return []

    def _parse_xml(self, xml_text: str) -> list[PubMedArticle]:
        """Parse PubMed XML response into PubMedArticle objects."""
        articles = []
        try:
            root = ET.fromstring(xml_text)
            for article_el in root.findall(".//PubmedArticle"):
                try:
                    art = self._parse_article(article_el)
                    if art:
                        articles.append(art)
                except Exception as e:
                    logger.debug(f"Article parse error: {e}")
        except ET.ParseError as e:
            logger.error(f"XML parse error: {e}")
        return articles

    def _parse_article(self, el) -> Optional[PubMedArticle]:
        citation = el.find(".//MedlineCitation")
        if citation is None:
            return None

        # PMID
        pmid_el = citation.find("PMID")
        pmid    = pmid_el.text if pmid_el is not None else "unknown"

        # Title
        title_el = citation.find(".//ArticleTitle")
        title    = "".join(title_el.itertext()) if title_el is not None else ""

        # Abstract (may have multiple AbstractText elements)
        abs_parts = [
            "".join(a.itertext())
            for a in citation.findall(".//AbstractText")
        ]
        abstract = " ".join(abs_parts).strip()

        # Authors
        authors = []
        for author_el in citation.findall(".//Author"):
            last  = author_el.findtext("LastName", "")
            first = author_el.findtext("ForeName", "")
            if last:
                authors.append(f"{last} {first}".strip())

        # Journal + year
        journal = citation.findtext(".//Journal/Title", "")
        year_el = citation.find(".//PubDate/Year")
        year    = int(year_el.text) if year_el is not None and year_el.text else None

        # DOI
        doi = None
        for id_el in citation.findall(".//ELocationID"):
            if id_el.get("EIdType") == "doi":
                doi = id_el.text
                break

        # MeSH terms
        mesh_terms = [
            d.findtext("DescriptorName", "")
            for d in citation.findall(".//MeshHeading")
        ]
        mesh_terms = [m for m in mesh_terms if m]

        # Keywords
        keywords = [
            kw.text for kw in citation.findall(".//Keyword") if kw.text
        ]

        return PubMedArticle(
            pmid       = pmid,
            title      = title.strip(),
            abstract   = abstract,
            authors    = authors[:6],
            journal    = journal,
            year       = year,
            doi        = doi,
            mesh_terms = mesh_terms[:10],
            keywords   = keywords[:10],
            url        = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        )

    async def search_and_fetch(
        self,
        query:       str,
        max_results: int = 15,
        date_range:  str = None,
    ) -> list[PubMedArticle]:
        """Convenience: search then fetch in one call."""
        pmids    = await self.search(query, max_results, date_range)
        articles = await self.fetch_articles(pmids)
        logger.info(f"PubMed: fetched {len(articles)} articles for '{query}'")
        return articles

    async def search_drug_literature(
        self,
        drug_name:      str,
        target_protein: str = None,
        disease:        str = None,
        max_results:    int = 10,
    ) -> list[PubMedArticle]:
        """
        Targeted search for drug discovery literature.
        Builds a structured query combining drug, target, and disease.
        """
        parts = [f'"{drug_name}"[Title/Abstract]']
        if target_protein:
            parts.append(f'"{target_protein}"[Title/Abstract]')
        if disease:
            parts.append(f'"{disease}"[Title/Abstract]')
        parts.append("drug discovery[MeSH Terms]")

        query = " AND ".join(parts)
        return await self.search_and_fetch(query, max_results)

    async def close(self):
        await self.client.aclose()
