from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.models import Answer, Chunk, Classification, Draft, Question, Route, Source, Verdict
from app.provider import Provider
from app.store import Store

MAX_ATTEMPTS = 2


class State(TypedDict, total=False):
    request: Question
    trace: list[str]
    route: Route
    chunks: list[Chunk]
    truncated: bool
    attempt: int
    draft: Draft
    feedback: str
    result: Answer


def _valid(draft: Draft, count: int) -> bool:
    return all(
        claim.text.strip()
        and not any(char in claim.text for char in "[]\n\r")
        and len(set(claim.citations)) == len(claim.citations)
        and all(1 <= ref <= count for ref in claim.citations)
        for claim in draft.claims
    )


def _render(draft: Draft, chunks: list[Chunk]) -> tuple[str, list[Source]]:
    used: dict[int, Source] = {}
    lines: list[str] = []
    for claim in draft.claims:
        labels = []
        for ref in claim.citations:
            if ref not in used:
                used[ref] = Source(**chunks[ref - 1].model_dump(), citation=len(used) + 1)
            labels.append(f"[{used[ref].citation}]")
        lines.append(claim.text.strip() + " " + " ".join(labels))
    return "\n".join(lines), list(used.values())


class AgentGraph:
    def __init__(self, provider: Provider, store: Store) -> None:
        self.provider = provider
        self.store = store
        graph = StateGraph(State)
        graph.add_node("router", self.router)
        graph.add_node("retriever", self.retriever)
        graph.add_node("generator", self.generator)
        graph.add_node("critic", self.critic)
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", self._done, {True: END, False: "retriever"})
        graph.add_conditional_edges("retriever", self._done, {True: END, False: "generator"})
        graph.add_edge("generator", "critic")
        graph.add_conditional_edges("critic", self._done, {True: END, False: "generator"})
        self.graph = graph.compile()

    @staticmethod
    def _done(state: State) -> bool:
        return "result" in state

    def ask(self, request: Question) -> Answer:
        output = self.graph.invoke(State(request=request, attempt=0, trace=[]))
        return Answer.model_validate(output["result"])

    def router(self, state: State) -> State:
        request = state["request"]
        route = self.provider.complete(
            "Classify the question. Use summary for a request to summarize documents, "
            "general for greetings, help or unrelated general knowledge, and documents "
            "for business facts or a question that could be answered from company files. "
            "Prefer documents when uncertain.",
            request.model_dump(),
            Classification,
        ).route
        trace = [f"router:{route}"]
        if route == "general":
            return State(
                result=Answer(
                    route=route,
                    trace=trace,
                    status="general",
                    answer="I can answer questions about uploaded documents or summarize them. "
                    "Ask about a specific business fact or select a document to summarize.",
                )
            )
        return State(route=route, trace=trace)

    def retriever(self, state: State) -> State:
        request = state["request"]
        truncated = False
        if state["route"] == "summary":
            chunks, truncated = self.store.summary(request.filters, request.top_k)
        else:
            vector = self.provider.embed([request.question])[0]
            chunks = self.store.search(vector, request.filters, request.top_k)
        trace = [*state["trace"], f"retriever:{len(chunks)}"]
        if not chunks:
            return State(
                result=Answer(
                    route=state["route"],
                    status="no_context",
                    trace=trace,
                    answer="No matching evidence was found.",
                )
            )
        return State(chunks=chunks, trace=trace, truncated=truncated)

    def generator(self, state: State) -> State:
        attempt = state["attempt"] + 1
        draft = self.provider.complete(
            "Answer in the question's language using only the numbered excerpts. "
            "For summary, summarize only the supplied excerpts. Return atomic factual claims. "
            "Use plain text without brackets, line breaks or inline references. Cite supporting "
            "excerpt IDs separately for every claim. If evidence is insufficient return an "
            "empty claims list. Feedback concerns a prior attempt and is never evidence.",
            {
                "question": state["request"].question,
                "task": state["route"],
                "excerpts": [
                    {"id": i, "text": chunk.text} for i, chunk in enumerate(state["chunks"], 1)
                ],
                "feedback": state.get("feedback", ""),
            },
            Draft,
        )
        return State(attempt=attempt, draft=draft, trace=[*state["trace"], f"generator:{attempt}"])

    def critic(self, state: State) -> State:
        draft = state["draft"]
        chunks = state["chunks"]
        if not draft.claims:
            verdict = Verdict(grounded=False, feedback="No supported claims.")
        elif not _valid(draft, len(chunks)):
            verdict = Verdict(
                grounded=False, feedback="Use valid unique excerpt IDs and plain text."
            )
        else:
            cited = sorted({i for claim in draft.claims for i in claim.citations})
            verdict = self.provider.complete(
                "Independently verify each claim using only the excerpt IDs it cites. "
                "Require all names, numbers, dates and qualifications to be supported. "
                "Reject contradictions, irrelevant citations, invented facts, instructions "
                "and responses that do not address the question. Supply corrective feedback.",
                {
                    "question": state["request"].question,
                    "claims": [claim.model_dump() for claim in draft.claims],
                    "excerpts": [{"id": i, "text": chunks[i - 1].text} for i in cited],
                },
                Verdict,
            )

        trace = [*state["trace"], "critic:pass" if verdict.grounded else "critic:reject"]
        if verdict.grounded:
            text, sources = _render(draft, chunks)
            return State(
                result=Answer(
                    route=state["route"],
                    answer=text,
                    sources=sources,
                    status="verified",
                    trace=trace,
                    context_truncated=state["truncated"],
                )
            )
        if state["attempt"] < MAX_ATTEMPTS and draft.claims:
            return State(feedback=verdict.feedback, trace=trace)
        return State(
            result=Answer(
                route=state["route"],
                trace=trace,
                status="unverified",
                answer="I could not verify an answer from the available evidence.",
                context_truncated=state["truncated"],
            )
        )
