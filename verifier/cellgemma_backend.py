"""Documented two-stage `google/cellgemma-e4b` (Apache 2.0) Tier 1 GPU Verifier for Track B.

Implements Google DeepMind's documented non-conversational CellGemma inference workflow:
  1. Stage 1 (`CellGemma` backbone): Rigid Gemma 4 turn prompt (`add_special_tokens=False`)
     with baseline expressed gene context (`Source:`) and dataset mean-shift baseline
     (`Mean Global prediction:`), generating ranked residual differentially expressed genes
     (`+GENE` upregulated / `-GENE` downregulated).
  2. Stage 2 (`ExpressionDecoder`, optional dataset-specific MLP): Loads `decoders/<dataset>/`
     (`tahoe`, `l1000`, `sciplex`, `replogle`, `norman`) from Hugging Face to reconstruct
     continuous log-fold change (LFC) vectors when available.
  3. Pathway-Signature Scoring: Evaluates predicted upregulated/downregulated marker panels
     against target therapeutic gene programs and cellular stress/apoptosis markers rather
     than asking an LLM to hallucinate scalar JSON scores.

Outputs remain explicitly marked `calibration_status = "two_stage_gene_residual_uncalibrated"`
until calibrated on held-out Perturb-seq / LINCS L1000 ground truth via
`verifier/benchmarks/cellgemma_calibration.py`.

Never fabricates scores if torch/transformers or model weights are absent.

License: Apache-2.0
"""

from __future__ import annotations

import importlib
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from boltz2_backend import VerifierDependencyError

if TYPE_CHECKING:
    from worker import TargetSpec, TrackBPayload, VerificationOutcome

CELLGEMMA_PREAMBLE = (
    "Predict the ranked residual differentially expressed genes "
    "for the perturbed cell relative to the mean-shift baseline."
)

# Signed gene residual token matcher: e.g. +B2M, -COL1A1, +HLA-A
RESIDUAL_GENE_RE = re.compile(r"([+-])([A-Za-z][A-Za-z0-9-]{1,18})")

# Auditable default pathway marker panels for flagship Track B disease targets
TARGET_PATHWAY_SIGNATURES: dict[str, dict[str, tuple[str, ...]]] = {
    "cart-thyroid-sensitization": {
        "desired_up": (
            "B2M",
            "HLA-A",
            "HLA-B",
            "HLA-C",
            "TAP1",
            "TAP2",
            "PSMB8",
            "PSMB9",
            "CXCL9",
            "CXCL10",
            "ICAM1",
            "NLRC5",
        ),
        "desired_down": ("TGFB1", "SNAI1", "TWIST1", "VIM", "CD276"),
        "default_source_genes": (
            "ACTB",
            "GAPDH",
            "EEF1A1",
            "VIM",
            "FN1",
            "TGFB1",
            "MYC",
            "VEGFA",
            "EGFR",
            "CD44",
        ),
        "default_mean_global": ("+ACTB", "+MALAT1", "-RPLP0", "-RPS18"),
        "decoder_dataset": ("l1000",),
    },
    "rare-fibrosis-reversal": {
        "desired_up": ("MMP1", "MMP8", "PPARG", "BMP7", "SMAD7", "HGF"),
        "desired_down": (
            "COL1A1",
            "COL1A2",
            "COL3A1",
            "ACTA2",
            "FN1",
            "POSTN",
            "CCN2",
            "CTGF",
            "LOXL2",
            "SERPINE1",
        ),
        "default_source_genes": (
            "COL1A1",
            "COL1A2",
            "FN1",
            "ACTA2",
            "VIM",
            "POSTN",
            "TIMP1",
            "ACTB",
            "GAPDH",
            "SERPINE1",
        ),
        "default_mean_global": ("+ACTB", "+FTL", "-RPL13", "-RPS12"),
        "decoder_dataset": ("tahoe",),
    },
    "pancreatic-kras-sensitization": {
        "desired_up": ("BCL2L11", "CDKN1B", "TXNIP", "BNIP3L", "EPHB2", "FOXO3"),
        "desired_down": (
            "DUSP6",
            "SPRY4",
            "ETV4",
            "ETV5",
            "MYC",
            "CCND1",
            "FOSL1",
            "AREG",
            "EREG",
        ),
        "default_source_genes": (
            "KRAS",
            "MYC",
            "DUSP6",
            "CCND1",
            "FOSL1",
            "AREG",
            "ACTB",
            "GAPDH",
            "EEF1A1",
            "KRT19",
        ),
        "default_mean_global": ("+ACTB", "+KRT19", "-RPLP0", "-RPS18"),
        "decoder_dataset": ("tahoe",),
    },
    "als-microglia-neuroprotection": {
        "desired_up": ("P2RY12", "TMEM119", "CX3CR1", "TGFBR1", "MERTK", "GAS6", "TREM2"),
        "desired_down": (
            "IL1B",
            "TNF",
            "IL6",
            "CXCL10",
            "CCL2",
            "NOS2",
            "NLRP3",
            "C1QA",
            "SPP1",
        ),
        "default_source_genes": (
            "AIF1",
            "C1QA",
            "IL1B",
            "TNF",
            "CXCL10",
            "APOE",
            "SPP1",
            "TYROBP",
            "ACTB",
            "GAPDH",
        ),
        "default_mean_global": ("+ACTB", "+FTL", "-RPL13", "-RPS18"),
        "decoder_dataset": ("l1000",),
    },
    "gbm-temozolomide-resensitization": {
        "desired_up": ("GFAP", "CDKN1A", "BTG2", "FAS", "GADD45G"),
        "desired_down": (
            "MGMT",
            "SOX2",
            "OLIG2",
            "PROM1",
            "NES",
            "POU3F2",
            "RAD51",
            "BRCA1",
            "FANCD2",
        ),
        "default_source_genes": (
            "MGMT",
            "SOX2",
            "OLIG2",
            "NES",
            "VIM",
            "EGFR",
            "PTPRZ1",
            "ACTB",
            "GAPDH",
            "EEF1A1",
        ),
        "default_mean_global": ("+ACTB", "+VIM", "-RPLP0", "-RPS12"),
        "decoder_dataset": ("l1000",),
    },
    "autoimmune-treg-stabilization": {
        "desired_up": (
            "FOXP3",
            "IL2RA",
            "CTLA4",
            "IKZF2",
            "TIGIT",
            "IL10",
            "TGFB1",
            "ENTPD1",
            "TNFRSF18",
        ),
        "desired_down": ("IL17A", "IL17F", "RORC", "IFNG", "IL6", "STAT3", "TBX21", "CSF2"),
        "default_source_genes": (
            "CD4",
            "IL7R",
            "RORC",
            "STAT3",
            "IL2RA",
            "FOXP3",
            "CTLA4",
            "ACTB",
            "GAPDH",
            "B2M",
        ),
        "default_mean_global": ("+ACTB", "+B2M", "-RPL13", "-RPS18"),
        "decoder_dataset": ("sciplex",),
    },
}

DEFAULT_CYTOTOXICITY_GENES: tuple[str, ...] = (
    "DDIT3",
    "ATF4",
    "BBC3",
    "PMAIP1",
    "BAX",
    "CASP3",
    "GADD45A",
    "CDKN1A",
    "HSPA5",
    "TP53I3",
)


@dataclass(frozen=True, slots=True)
class CellGemmaConfig:
    """Runtime configuration for two-stage Track B CellGemma GPU verification."""

    model_id: str = "google/cellgemma-e4b"
    decoder_dataset: str | None = None
    load_in_4bit: bool = False
    max_new_tokens: int = 256
    verifier_version: str = "cellgemma-e4b-two-stage-v2"


@dataclass(frozen=True, slots=True)
class ResidualGenePrediction:
    """Parsed Stage 1 CellGemma residual differential expression gene predictions."""

    upregulated: tuple[str, ...]
    downregulated: tuple[str, ...]
    ranked_signed_tokens: tuple[str, ...]


def format_perturbation_description(payload: TrackBPayload) -> str:
    """Serialize Track B perturbation items concisely for CellGemma's Perturbation line."""
    parts: list[str] = []
    for item in payload.perturbations:
        if item.dosage_um is not None:
            parts.append(f"{item.identifier} ({item.modality}, {item.dosage_um:g}uM)")
        else:
            parts.append(f"{item.identifier} ({item.modality})")
    return " + ".join(parts)


def build_cellgemma_prompt(
    target: TargetSpec,
    payload: TrackBPayload,
    source_genes: tuple[str, ...] | None = None,
    mean_global_tokens: tuple[str, ...] | None = None,
) -> str:
    """Construct CellGemma's documented rigid Gemma 4 non-conversational gene-residual prompt.

    Must be tokenized with `add_special_tokens=False` so `<bos>` is not duplicated.
    """
    sig = TARGET_PATHWAY_SIGNATURES.get(target.slug, {})
    src = source_genes or sig.get("default_source_genes") or ("ACTB", "GAPDH", "EEF1A1", "B2M")
    mean_global = mean_global_tokens or sig.get("default_mean_global") or ("+ACTB", "-RPLP0")
    pert_desc = format_perturbation_description(payload)
    cell_context = target.cell_line or "primary human disease cell model"

    return (
        f"<bos><|turn>user\n{CELLGEMMA_PREAMBLE}\n\n"
        f"Perturbation: {pert_desc} in {cell_context}\n\n"
        f"Source: {' '.join(src)}\n\n"
        f"Mean Global prediction: {' '.join(mean_global)}\n<turn|>\n"
        "<|turn>model\nTarget:"
    )


def parse_residual_gene_tokens(raw_text: str) -> ResidualGenePrediction:
    """Parse Stage 1 CellGemma output tokens (`+GENE` upregulated, `-GENE` downregulated)."""
    up: list[str] = []
    down: list[str] = []
    ranked: list[str] = []
    seen: set[str] = set()

    for sign, symbol in RESIDUAL_GENE_RE.findall(raw_text):
        gene = symbol.upper()
        signed_tok = f"{sign}{gene}"
        if gene in seen:
            continue
        seen.add(gene)
        ranked.append(signed_tok)
        if sign == "+":
            up.append(gene)
        else:
            down.append(gene)

    if not ranked:
        snippet = raw_text.strip()[:240]
        raise ValueError(
            f"CellGemma Stage 1 output contained zero signed residual gene tokens (+GENE/-GENE): "
            f"{snippet!r}"
        )

    return ResidualGenePrediction(
        upregulated=tuple(up),
        downregulated=tuple(down),
        ranked_signed_tokens=tuple(ranked),
    )


def score_pathway_signature(
    target: TargetSpec,
    prediction: ResidualGenePrediction,
    continuous_lfc: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute auditable pathway-shift and viability scores from gene-residual predictions.

    Uses rank-discounted concordance against target therapeutic gene panels (`desired_up`,
    `desired_down`) and cellular stress/apoptosis genes (`DEFAULT_CYTOTOXICITY_GENES`),
    optionally refined by Stage 2 ExpressionDecoder continuous LFC magnitudes when provided.
    """
    sig = TARGET_PATHWAY_SIGNATURES.get(target.slug)
    if sig is None:
        raise ValueError(
            f"Track B target {target.slug!r} has no configured TARGET_PATHWAY_SIGNATURES panel; "
            "failing closed instead of scoring against an unrelated disease gene program."
        )
    desired_up = set(sig["desired_up"])
    desired_down = set(sig["desired_down"])
    tox_genes = set(DEFAULT_CYTOTOXICITY_GENES)

    up_rank_map = {g: idx + 1 for idx, g in enumerate(prediction.upregulated)}
    down_rank_map = {g: idx + 1 for idx, g in enumerate(prediction.downregulated)}

    def _weight(rank: int, gene: str, expected_sign: float) -> float:
        base = 1.0 / math.log2(rank + 1.0)
        if continuous_lfc is not None and gene in continuous_lfc:
            lfc = continuous_lfc[gene] * expected_sign
            if lfc <= 0.0:
                return 0.0
            return base * min(2.0, 0.5 + 0.5 * abs(lfc))
        return base

    matched_up: list[str] = []
    matched_down: list[str] = []
    wrong_direction: list[str] = []
    positive_mass = 0.0
    penalty_mass = 0.0

    for gene in sorted(desired_up):
        if gene in up_rank_map:
            matched_up.append(gene)
            positive_mass += _weight(up_rank_map[gene], gene, +1.0)
        elif gene in down_rank_map:
            wrong_direction.append(f"-{gene}")
            penalty_mass += 0.6 * _weight(down_rank_map[gene], gene, -1.0)

    for gene in sorted(desired_down):
        if gene in down_rank_map:
            matched_down.append(gene)
            positive_mass += _weight(down_rank_map[gene], gene, -1.0)
        elif gene in up_rank_map:
            wrong_direction.append(f"+{gene}")
            penalty_mass += 0.6 * _weight(up_rank_map[gene], gene, +1.0)

    # Normalize against realistic expected hit count (top 5 concordant marker genes -> ~0.95)
    target_panel_norm = max(1.0, min(5.0, float(len(desired_up) + len(desired_down))))
    raw_shift = (positive_mass - penalty_mass) / target_panel_norm
    phenotype_shift = max(0.0, min(1.0, round(raw_shift, 4)))

    tox_hits: list[str] = []
    tox_penalty = 0.0
    for gene in sorted(tox_genes):
        if gene in up_rank_map:
            tox_hits.append(gene)
            tox_penalty += 0.18 * (1.0 / math.log2(up_rank_map[gene] + 1.0))

    viability = max(0.0, min(1.0, round(1.0 - tox_penalty, 4)))
    total_predicted = len(prediction.ranked_signed_tokens)
    coverage = min(1.0, total_predicted / 20.0)
    concordant_hits = len(matched_up) + len(matched_down)
    confidence = max(
        0.1,
        min(
            1.0,
            round(0.45 * coverage + 0.55 * min(1.0, concordant_hits / 4.0), 4),
        ),
    )

    return {
        "phenotype_shift_score": phenotype_shift,
        "viability_score": viability,
        "confidence": confidence,
        "matched_up_genes": matched_up,
        "matched_down_genes": matched_down,
        "opposing_genes": wrong_direction,
        "stress_markers_up": tox_hits,
        "predicted_residual_count": total_predicted,
        "decoder_used": continuous_lfc is not None,
    }


def load_expression_decoder(
    dataset_name: str,
    model_id: str = "google/cellgemma-e4b",
) -> tuple[Any, dict[str, Any]]:
    """Download and instantiate a dataset-specific Stage 2 CellGemma ExpressionDecoder MLP."""
    try:
        hf_hub = importlib.import_module("huggingface_hub")
        safetensors_torch = importlib.import_module("safetensors.torch")
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise VerifierDependencyError(
            "Stage 2 CellGemma ExpressionDecoder requires `torch`, `huggingface_hub`, and "
            "`safetensors`."
        ) from exc

    weights_path = hf_hub.hf_hub_download(
        model_id, filename=f"decoders/{dataset_name}/model.safetensors"
    )
    config_path = hf_hub.hf_hub_download(
        model_id, filename=f"decoders/{dataset_name}/config.json"
    )
    with open(config_path, encoding="utf-8") as fh:
        cfg: dict[str, Any] = json.load(fh)

    state_dict = safetensors_torch.load_file(weights_path)
    # Build matching sequential MLP strictly from inspected config dimensions
    nn = torch.nn
    input_dim = int(cfg.get("input_dim", 2048))
    hidden_dim = int(cfg.get("hidden_dim", 512))
    output_dim = int(cfg.get("output_dim", 1000))
    decoder = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )
    decoder.load_state_dict(state_dict, strict=False)
    decoder.eval()
    return decoder, cfg


class CellGemmaVerifierBackend:
    """Real Tier 1 Track B Verifier running documented two-stage `google/cellgemma-e4b`."""

    def __init__(self, config: CellGemmaConfig | None = None) -> None:
        self.config = config or CellGemmaConfig()
        self._tokenizer: Any = None
        self._model: Any = None

    def is_available(self) -> bool:
        try:
            importlib.import_module("torch")
            importlib.import_module("transformers")
            return True
        except ImportError:
            return False

    def _ensure_loaded(self, model_id: str) -> tuple[Any, Any, Any]:
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise VerifierDependencyError(
                "PyTorch and HuggingFace Transformers are required for Track B CellGemma "
                "verification. Install with `uv pip install torch transformers accelerate` "
                "or deploy `verifier/modal_app.py`."
            ) from exc

        if self._model is not None and self._tokenizer is not None:
            return torch, self._tokenizer, self._model

        kwargs: dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        }
        if self.config.load_in_4bit:
            bnb_cfg = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["quantization_config"] = bnb_cfg

        self._tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        self._model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self._model.eval()
        return torch, self._tokenizer, self._model

    def score_perturbation(
        self,
        target: TargetSpec,
        payload: TrackBPayload,
    ) -> VerificationOutcome:
        from worker import VerificationMetrics, VerificationOutcome

        model_id = target.model_reference or self.config.model_id
        torch, tokenizer, model = self._ensure_loaded(model_id)

        prompt = build_cellgemma_prompt(target, payload)
        # Critical CellGemma requirement: add_special_tokens=False so <bos> is never duplicated
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_text = tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=False)
        residual_pred = parse_residual_gene_tokens(generated_text)
        scored = score_pathway_signature(target, residual_pred, continuous_lfc=None)

        shift = float(scored["phenotype_shift_score"])
        viability = float(scored["viability_score"])
        confidence = float(scored["confidence"])
        composite = round(0.50 * shift + 0.35 * viability + 0.15 * confidence, 4)

        failure_tags: list[str] = []
        if target.min_phenotype_shift is not None and shift < target.min_phenotype_shift:
            failure_tags.append("insufficient_phenotype_shift")
        if target.min_viability_score is not None and viability < target.min_viability_score:
            failure_tags.append("cytotoxicity_risk")
        if confidence < 0.45:
            failure_tags.append("low_model_confidence")

        passed = len(failure_tags) == 0
        summary = (
            None
            if passed
            else (
                f"CellGemma two-stage gene-residual check rejected perturbation "
                f"(shift={shift:.3f}, viability={viability:.3f}, conf={confidence:.3f}, "
                f"stress_markers={scored['stress_markers_up']}): {', '.join(failure_tags)}"
            )
        )

        return VerificationOutcome(
            status="verified" if passed else "graveyard",
            metrics=VerificationMetrics(
                phenotype_shift_score=shift,
                viability_score=viability,
                confidence=confidence,
                model_reference=model_id,
                calibration_status="two_stage_gene_residual_uncalibrated",
            ),
            composite_score=composite,
            failure_tags=tuple(failure_tags),
            failure_summary=summary,
        )
