"""Offline, extractive provider for the same LangGraph contracts as the live models."""

import hashlib
import math
import re
from typing import TypeVar

from pydantic import BaseModel, Field

from app.models import Claim, Classification, Draft, Route, Verdict

T = TypeVar("T", bound=BaseModel)

_STOP_WORDS = """a an the and or in to at on for of from by with is are was were do did does
    what which how much many when who where has have this that document documents
    change changed report reported mentioned according tell me about please
    и или а по от за на в во к из у о об для с со как что где когда кто сколько
    какой какая какие какое каков какова был была было были ли это документ
    документа документе отчете отчет расскажи про покажи пожалуйста"""  # noqa: RUF001
_STOP = frozenset(_STOP_WORDS.split())
_SUMMARY = re.compile(
    r"\b(summary|summari[sz]\w*|overview|recap|tl;dr|резюме|саммари|обзор|"
    r"кратк\w*|сводк\w*|подытож\w*|суммиру\w*|основные выводы)\b"
)
_GENERAL = re.compile(
    r"(hi|hello|help|thanks|what can you do|привет|здравствуйте|"
    r"помощь|спасибо|что ты умеешь)[!?. ]*"
)
_FIGURES = re.compile(r"\b(key figures|financial metrics|ключевые показатели|цифры)\b")
_AMOUNT = re.compile(
    r"[%$€£₽]|\b(revenue|profit|costs?|sales|margin|budget|usd|eur|million|billion|"
    r"выруч\w*|прибыл\w*|расход\w*|продаж\w*|бюджет\w*|млн|млрд|"
    r"руб\w*)\b"  # noqa: RUF001 - Russian abbreviation for rubles
)
_DATES = re.compile(r"\b(deadlines?|due|obligations?|срок\w*|дедлайн\w*|обязательств\w*)\b")


class Excerpt(BaseModel):
    id: int
    text: str


class Evidence(BaseModel):
    question: str
    excerpts: list[Excerpt]
    claims: list[Claim] = Field(default_factory=list)


def _route(question: str) -> Route:
    text = question.strip().casefold()
    if _SUMMARY.search(text):
        return "summary"
    return "general" if _GENERAL.fullmatch(text) else "documents"


def _terms(text: str) -> set[str]:
    # Keep the original text for quotations. Normalize only the search features.
    text = text.casefold().replace("ё", "е")  # noqa: RUF001 - Cyrillic letters
    terms: set[str] = set()
    for word in re.findall(r"[^\W_]+", text):
        if word in _STOP:
            continue
        if re.fullmatch("[а-я]{6,}", word):  # noqa: RUF001 - Cyrillic range
            word = word[:5]
        elif len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        terms.add(word)
    if _FIGURES.search(text) or (_AMOUNT.search(text) and re.search(r"\d", text)):
        terms.add("#figures")
    if _DATES.search(text):
        terms.add("#deadlines")
    return terms


def _sentences(text: str) -> list[str]:
    # Keep bracketed source text from impersonating server-generated citation IDs.
    parts = re.split(r"(?<=[.!?])\s+|[\r\n]+", text)
    return [s.strip() for s in parts if s.strip() and "[" not in s and "]" not in s]


def _draft(data: Evidence, summary: bool) -> Draft:
    query = _terms(data.question)
    if not _FIGURES.search(data.question.casefold()):
        query.discard("#figures")
    # A shared year or quarter alone cannot answer a question about a different metric.
    topics = {term for term in query if not re.fullmatch(r"q?[0-9]+", term)}
    ranked: list[tuple[int, int, str]] = []
    for excerpt in data.excerpts:
        for index, sentence in enumerate(_sentences(excerpt.text)):
            if summary:
                # Take one sentence per excerpt before returning to longer passages.
                score = -index
            else:
                matches = query & _terms(sentence)
                if not matches or (topics and not matches.intersection(topics)):
                    continue
                score = len(matches)
            ranked.append((score, excerpt.id, sentence))

    ranked.sort(key=lambda item: item[0], reverse=True)
    claims: list[Claim] = []
    seen: set[str] = set()
    for score, ref, text in ranked:
        if not summary and score < ranked[0][0]:
            break
        if text not in seen:
            claims.append(Claim(text=text, citations=[ref]))
            seen.add(text)
        if len(claims) == (5 if summary else 3):
            break
    return Draft(claims=claims)


def _grade(data: Evidence) -> Verdict:
    evidence = {item.id: set(_sentences(item.text)) for item in data.excerpts}
    supported = bool(data.claims) and all(
        claim.text in evidence.get(ref, set()) for claim in data.claims for ref in claim.citations
    )
    return Verdict(
        grounded=supported, feedback="" if supported else "Quote the cited sentence exactly."
    )


class DemoProvider:
    """Feature hashing, rule-based routing and extractive mock generation, without network I/O."""

    DIMENSIONS = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.DIMENSIONS
            for term in _terms(text):
                digest = hashlib.blake2b(term.encode(), digest_size=8).digest()
                vector[int.from_bytes(digest, "big") % self.DIMENSIONS] += 1
            length = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / length for value in vector])
        return vectors

    def complete(self, instruction: str, data: dict[str, object], schema: type[T]) -> T:
        # Dispatch on the graph's output schema, never on a prompt substring.
        result: BaseModel
        if schema is Classification:
            result = Classification(route=_route(str(data["question"])))
        elif schema is Draft:
            result = _draft(Evidence.model_validate(data), data["task"] == "summary")
        elif schema is Verdict:
            result = _grade(Evidence.model_validate(data))
        else:
            raise ValueError(f"Unsupported demo output: {schema.__name__}")
        return schema.model_validate(result)
