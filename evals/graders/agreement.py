"""Agreement between the judge's scores and the human labels.

Per criterion: exact-match rate, weighted kappa and a confusion matrix.
Overall: exact-match rate and weighted kappa pooled over every (case, criterion) pair.

Only outputs that passed the schema and range checks can be compared, so the caller
passes just those and reports how many were left out.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from evals.metrics import confusion_matrix, exact_match_rate, weighted_kappa
from judge.schema import CRITERIA

ScorePair = tuple[Mapping[str, int], Mapping[str, int]]  # (human labels, judge scores)


@dataclass(frozen=True)
class CriterionAgreement:
    n: int
    exact_match: float | None
    weighted_kappa: float | None
    confusion: list[list[int]]  # confusion[human][judge]


@dataclass(frozen=True)
class AgreementReport:
    n_outputs: int  # judge outputs compared
    n_pairs: int  # n_outputs x number of criteria
    exact_match: float | None
    weighted_kappa: float | None
    kappa_weights: str
    per_criterion: dict[str, CriterionAgreement]

    def to_dict(self) -> dict:
        return {
            "n_outputs": self.n_outputs,
            "n_pairs": self.n_pairs,
            "exact_match": self.exact_match,
            "weighted_kappa": self.weighted_kappa,
            "kappa_weights": self.kappa_weights,
            "per_criterion": {
                name: {
                    "n": item.n,
                    "exact_match": item.exact_match,
                    "weighted_kappa": item.weighted_kappa,
                    "confusion": item.confusion,
                }
                for name, item in self.per_criterion.items()
            },
        }


def grade_agreement(pairs: Sequence[ScorePair], weights: str = "quadratic") -> AgreementReport:
    all_human: list[int] = []
    all_judge: list[int] = []
    per_criterion: dict[str, CriterionAgreement] = {}

    for criterion in CRITERIA:
        human = [expected[criterion] for expected, _ in pairs]
        judge = [judged[criterion] for _, judged in pairs]
        per_criterion[criterion] = CriterionAgreement(
            n=len(human),
            exact_match=exact_match_rate(human, judge),
            weighted_kappa=weighted_kappa(human, judge, weights=weights),
            confusion=confusion_matrix(human, judge),
        )
        all_human.extend(human)
        all_judge.extend(judge)

    return AgreementReport(
        n_outputs=len(pairs),
        n_pairs=len(all_human),
        exact_match=exact_match_rate(all_human, all_judge),
        weighted_kappa=weighted_kappa(all_human, all_judge, weights=weights),
        kappa_weights=weights,
        per_criterion=per_criterion,
    )
