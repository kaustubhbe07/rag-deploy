from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langsmith import traceable
from pydantic import BaseModel, Field

from src.config import configure_langsmith, get_settings
from src.schemas import SourceCitation

_settings = get_settings()
configure_langsmith(_settings)

RoutePrepareFn = Callable[..., tuple[str, list[SourceCitation], int]]

_GREETING_PATTERN = re.compile(
    r"^\s*(?:"
    r"hi|hello|hey|howdy|greetings|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you(?:\s+doing)?|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|"
    r"bye|goodbye|see\s+you"
    r")[\s!.,?]*$",
    re.IGNORECASE,
)

_DEFINITION_PATTERN = re.compile(
    r"^\s*(?:"
    r"what\s+(?:is|are)\s+the\s+meaning\s+of\b|"
    r"what\s+does\s+.+?\s+mean\b|"
    r"define\s+\S+"
    r")",
    re.IGNORECASE,
)

_DOCUMENT_ANCHOR_PATTERN = re.compile(
    r"\b(?:document|documents|doc|docs|pdf|docx|file|files|policy|policies|"
    r"report|reports|manual|playbook|catalog|guide|company|our|internal|"
    r"uploaded|section|page|according\s+to)\b",
    re.IGNORECASE,
)

_FOLLOWUP_PRONOUN_PATTERN = re.compile(
    r"\b(?:it|this|that|these|those|they|them)\b",
    re.IGNORECASE,
)


class RouteDecision(BaseModel):
    """Structured output returned by the query router."""

    route: str = Field(..., description="Exact name of the selected route.")
    reason: str = Field(default="", description="Brief explanation for the chosen route.")


@dataclass(frozen=True)
class RouteConfig:
    """Declarative definition for a query route."""

    name: str
    description: str
    examples: tuple[str, ...] = ()
    requires_index: bool = False
    prepare_fn: RoutePrepareFn | None = None


DEFAULT_ROUTES: tuple[RouteConfig, ...] = (
    RouteConfig(
        name="general_query",
        description=(
            "General conversation, greetings, small talk, general knowledge, "
            "word/concept definitions or meanings ('what is the meaning of ...', "
            "'what does ... mean', 'define ...'), math/coding help, or questions "
            "not asking for facts from uploaded documents or company policies."
        ),
        examples=(
            "Hello, how can you help me?",
            "What is the meaning of the staffing level?",
            "What is the difference between TCP and UDP?",
            "Write a Python function to reverse a string.",
        ),
        requires_index=False,
    ),
    RouteConfig(
        name="rag_query",
        description=(
            "Questions asking for specific facts, numbers, rules, or procedures "
            "from the uploaded documents, company policies, reports, pricing, "
            "or products, or direct follow-ups referencing a previous document answer."
        ),
        examples=(
            "What is our annual leave carry-over policy?",
            "What minimum staffing level is required in our leave policy?",
            "Summarize the FY2025 revenue highlights.",
            "What discount applies to enterprise plans?",
        ),
        requires_index=True,
    ),
)

_ROUTE_REGISTRY: dict[str, RouteConfig] = {route.name: route for route in DEFAULT_ROUTES}


def register_route(route: RouteConfig) -> None:
    """Register or replace a route in the global route registry."""
    name = route.name.strip()
    if not name:
        raise ValueError("Route name must be non-empty.")
    _ROUTE_REGISTRY[name] = replace(route, name=name)


def bind_route_handler(name: str, prepare_fn: RoutePrepareFn) -> None:
    """Attach a prepare handler to an already-registered route."""
    existing = _ROUTE_REGISTRY.get(name)
    if existing is None:
        raise KeyError(f"Cannot bind handler to unknown route: {name}")
    _ROUTE_REGISTRY[name] = replace(existing, prepare_fn=prepare_fn)


def get_route(name: str) -> RouteConfig | None:
    """Look up a registered route by name."""
    return _ROUTE_REGISTRY.get(name)


def list_routes() -> list[RouteConfig]:
    """Return all currently registered routes in registration order."""
    return list(_ROUTE_REGISTRY.values())


def reset_routes() -> None:
    """Restore the built-in default route definitions (useful for tests)."""
    _ROUTE_REGISTRY.clear()
    for route in DEFAULT_ROUTES:
        _ROUTE_REGISTRY[route.name] = route


def format_routes_for_prompt(routes: list[RouteConfig] | None = None) -> str:
    """Render registered routes into a prompt-friendly bullet list."""
    active_routes = routes if routes is not None else list_routes()
    blocks: list[str] = []
    for route in active_routes:
        lines = [f"- `{route.name}`: {route.description}"]
        if route.examples:
            joined = "; ".join(f'"{ex}"' for ex in route.examples)
            lines.append(f"  Examples: {joined}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


@lru_cache(maxsize=4)
def load_router_prompt(
    prompt_path: str | Path | None = None,
) -> PromptTemplate:
    """Load and cache the router classification prompt template."""
    path = Path(prompt_path or get_settings().router_prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"Router prompt file not found: {path}")

    template_text = path.read_text(encoding="utf-8")
    return PromptTemplate(
        template=template_text,
        input_variables=["routes_description", "default_route", "chat_history", "question"],
    )


@lru_cache(maxsize=1)
def get_router_llm() -> BaseChatModel:
    """Return a cached chat model instance dedicated to query routing."""
    settings = get_settings()
    model_name = settings.router_model.strip() or settings.llm_model

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = settings.resolved_llm_api_key
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY (or GROQ_API_KEY / XAI_API_KEY / OPENAI_API_KEY) "
                "is required when LLM_PROVIDER=openai."
            )
        kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": 0.0,
            "api_key": api_key,
        }
        if settings.llm_base_url.strip():
            kwargs["base_url"] = settings.llm_base_url.strip()
        return ChatOpenAI(**kwargs)

    from langchain_ollama import ChatOllama

    ollama_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.0,
        "reasoning": False,
        "num_ctx": min(settings.llm_num_ctx, 4096),
    }
    if settings.ollama_base_url:
        ollama_kwargs["base_url"] = settings.ollama_base_url
    return ChatOllama(**ollama_kwargs)


def _format_router_history(messages: list[dict] | None, max_messages: int = 4) -> str:
    """Format the most recent conversation turns for routing context."""
    if not messages:
        return "No previous conversation."

    lines: list[str] = []
    for message in messages[-max_messages:]:
        role = message.get("role", "user")
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        label = "User" if role == "user" else "Assistant"
        if len(content) > 300:
            content = content[:297] + "..."
        lines.append(f"{label}: {content}")
    return "\n".join(lines) if lines else "No previous conversation."


def _match_fast_route(question: str, valid_routes: set[str]) -> RouteDecision | None:
    """Handle obvious conversational or standalone definition queries without an LLM call."""
    if "general_query" in valid_routes:
        if _GREETING_PATTERN.match(question):
            return RouteDecision(
                route="general_query",
                reason="Matched conversational greeting fast-path.",
            )
        if (
            _DEFINITION_PATTERN.match(question)
            and not _DOCUMENT_ANCHOR_PATTERN.search(question)
            and not _FOLLOWUP_PRONOUN_PATTERN.search(question)
        ):
            return RouteDecision(
                route="general_query",
                reason="Matched standalone general definition fast-path.",
            )
    return None


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from LLM text output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _normalize_decision(
    raw: Any,
    valid_routes: set[str],
    default_route: str,
) -> RouteDecision:
    """Validate an LLM routing output and fall back safely on unknown routes."""
    candidate_route = ""
    reason = ""

    if isinstance(raw, RouteDecision):
        candidate_route = raw.route.strip()
        reason = raw.reason.strip()
    elif isinstance(raw, dict):
        candidate_route = str(raw.get("route", "")).strip()
        reason = str(raw.get("reason", "")).strip()
    else:
        text = raw.content if hasattr(raw, "content") else str(raw)
        parsed = _extract_json_object(str(text))
        if parsed:
            candidate_route = str(parsed.get("route", "")).strip()
            reason = str(parsed.get("reason", "")).strip()

    if candidate_route in valid_routes:
        return RouteDecision(route=candidate_route, reason=reason)

    return RouteDecision(
        route=default_route,
        reason=f"Fallback to default route '{default_route}' (unrecognized output).",
    )


@traceable(name="query_router", run_type="chain")
def classify_route(
    question: str,
    chat_history: list[dict] | None = None,
    route_override: str | None = None,
) -> RouteDecision:
    """Select the route that should handle the user's question."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    routes = list_routes()
    valid_routes = {r.name for r in routes}
    if not valid_routes:
        raise RuntimeError("No routes are registered.")

    settings = get_settings()
    default_route = (
        settings.router_default_route
        if settings.router_default_route in valid_routes
        else routes[0].name
    )

    if route_override is not None:
        override = route_override.strip()
        if override not in valid_routes:
            supported = ", ".join(sorted(valid_routes))
            raise ValueError(f"Unknown route '{override}'. Supported routes: {supported}.")
        return RouteDecision(route=override, reason="Explicit route override.")

    if not settings.router_enabled:
        return RouteDecision(route=default_route, reason="Router disabled; using default route.")

    fast_decision = _match_fast_route(cleaned_question, valid_routes)
    if fast_decision is not None:
        return fast_decision

    prompt = load_router_prompt().format(
        routes_description=format_routes_for_prompt(routes),
        default_route=default_route,
        chat_history=_format_router_history(chat_history),
        question=cleaned_question,
    )

    llm = get_router_llm()
    try:
        structured_llm = llm.with_structured_output(RouteDecision)
        raw_decision = structured_llm.invoke(prompt)
    except Exception:
        try:
            raw_decision = llm.invoke(prompt)
        except Exception as exc:
            return RouteDecision(
                route=default_route,
                reason=f"Router LLM failed ({exc}); fell back to '{default_route}'.",
            )

    return _normalize_decision(raw_decision, valid_routes, default_route)
