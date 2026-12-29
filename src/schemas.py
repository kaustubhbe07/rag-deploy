from dataclasses import dataclass,field

@dataclass
class SourceCitation:
    filename: str
    page: int | None = None
    section: list[str] = field(default_factory=list)
    preview: str = ""

@dataclass
class RAGResponse:
    answer: str
    sources: list[SourceCitation] = field(default_factory=list)
    num_chunks: int = 0
    route: str | None = None
