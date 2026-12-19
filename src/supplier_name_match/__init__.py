"""Find supplier names that are the same company.

Normalize, recall from memory, cluster, adjudicate, promote. Rows a reviewer
answered after the last run are loaded as truth before anything else happens,
so the workflow spends inference only on names it has not seen before.
"""

from .cluster import Cluster, cluster
from .corrections import Answer, load_answered, pending_count, sync_queue
from .definition import Depth, ResolutionDefinition
from .embedding import HashingEmbedder, OpenAIEmbedder, cosine
from .evaluation import Scorecard, score
from .golden import GoldenRecord, GoldenStore
from .judge import (
    AssignmentModel,
    Judge,
    JudgeProvider,
    JudgeResponse,
    OpenAIJudge,
    SchemaError,
    parse_verdict,
)
from .model import Decision, Mention, Resolution, ReviewItem, RunReport
from .parse import LegalForm, ParsedName, legal_forms, parse_company_name
from .normalize import Normalized, normalize, normalize_all
from .workflow import Workflow, WorkflowResult, run_once

__all__ = [
    "Cluster", "cluster", "Answer", "load_answered", "pending_count", "sync_queue",
    "Depth", "ResolutionDefinition", "HashingEmbedder", "OpenAIEmbedder", "cosine",
    "Scorecard", "score", "GoldenRecord", "GoldenStore", "Judge", "JudgeProvider",
    "JudgeResponse", "AssignmentModel",
    "OpenAIJudge", "SchemaError", "parse_verdict", "Decision", "Mention", "Resolution",
    "ReviewItem", "RunReport", "Normalized", "normalize", "normalize_all",
    "LegalForm", "ParsedName", "legal_forms", "parse_company_name",
    "Workflow", "WorkflowResult", "run_once",
]

__version__ = "0.1.0"
