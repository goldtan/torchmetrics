# Copyright The Lightning team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from functools import partial
from typing import Callable, Optional, Union

import numpy as np
import pytest
import torch
from torch import Tensor
from typing_extensions import Literal

from torchmetrics.functional.retrieval.ndcg import retrieval_normalized_dcg
from torchmetrics.functional.retrieval.signed_ndcg import retrieval_signed_normalized_dcg
from torchmetrics.retrieval.ndcg import RetrievalNormalizedDCG
from torchmetrics.retrieval.signed_ndcg import RetrievalSignedNormalizedDCG
from unittests import BATCH_SIZE, EXTRA_DIM, NUM_BATCHES
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester
from unittests.retrieval._inputs import _Input
from unittests.retrieval.helpers import (
    RetrievalMetricTester,
    _custom_aggregate_fn,
    _retrieval_aggregate,
    get_group_indexes,
)

seed_all(42)

_signed_input = _Input(
    indexes=torch.randint(high=10, size=(NUM_BATCHES, BATCH_SIZE)),
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE),
    target=torch.randint(low=-1, high=2, size=(NUM_BATCHES, BATCH_SIZE)),
)

_signed_input_extra = _Input(
    indexes=torch.randint(high=10, size=(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM)),
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
    target=torch.randint(low=-1, high=2, size=(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM)),
)

_signed_input_no_positive = _Input(
    indexes=torch.randint(high=10, size=(NUM_BATCHES, BATCH_SIZE)),
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE),
    target=torch.randint(low=-1, high=1, size=(NUM_BATCHES, BATCH_SIZE)),
)

_signed_input_ignore_index = _Input(
    indexes=torch.randint(high=10, size=(NUM_BATCHES, BATCH_SIZE)),
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE),
    target=torch.randint(low=-1, high=2, size=(NUM_BATCHES, BATCH_SIZE)).masked_fill(
        mask=torch.randn(NUM_BATCHES, BATCH_SIZE) > 0.5, value=-100
    ),
)

_class_inputs = {
    "argnames": "indexes,preds,target",
    "argvalues": [
        (_signed_input.indexes, _signed_input.preds, _signed_input.target),
        (_signed_input_extra.indexes, _signed_input_extra.preds, _signed_input_extra.target),
        (_signed_input_no_positive.indexes, _signed_input_no_positive.preds, _signed_input_no_positive.target),
    ],
}

_functional_inputs = {
    "argnames": "preds,target",
    "argvalues": [
        (_signed_input.preds, _signed_input.target),
        (_signed_input_extra.preds, _signed_input_extra.target),
        (_signed_input_no_positive.preds, _signed_input_no_positive.target),
    ],
}


def _reference_sndcg(
    target: np.ndarray, preds: np.ndarray, top_k: Optional[int] = None, gamma: float = 1.0
) -> np.ndarray:
    """Signed nDCG of one query, adapted from the evaluation code of arXiv:2609.33346 (``sndcg_at_k``)."""
    k = len(preds) if top_k is None else top_k
    topk_items = np.argsort(-preds, kind="stable")[:k]
    pos_items = set(np.flatnonzero(target == 1).tolist())
    neg_items = set(np.flatnonzero(target == -1).tolist())
    sdcg = 0.0
    for i, item in enumerate(topk_items):
        discount = 1.0 / np.log2(i + 2)
        if item in pos_items:
            sdcg += discount
        elif item in neg_items:
            sdcg -= gamma * discount
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(pos_items), k)))
    return np.array(sdcg / idcg if idcg > 0 else 0.0)


def _reference_functional(
    preds: Union[Tensor, np.ndarray], target: Union[Tensor, np.ndarray], top_k: Optional[int] = None, gamma: float = 1.0
) -> np.ndarray:
    """Signed nDCG of a whole batch treated as one query."""
    preds = preds.cpu().numpy() if isinstance(preds, Tensor) else np.asarray(preds)
    target = target.cpu().numpy() if isinstance(target, Tensor) else np.asarray(target)
    return _reference_sndcg(target.flatten(), preds.flatten(), top_k=top_k, gamma=gamma)


def _reference_grouped(
    preds: Union[Tensor, np.ndarray],
    target: Union[Tensor, np.ndarray],
    indexes: Optional[np.ndarray] = None,
    empty_target_action: str = "skip",
    ignore_index: Optional[int] = None,
    top_k: Optional[int] = None,
    gamma: float = 1.0,
    aggregation: Union[Literal["mean", "median", "min", "max"], Callable] = "mean",
) -> np.ndarray:
    """Group by query like the module does; a query is empty when it has no positive target."""
    preds = preds.cpu().numpy() if isinstance(preds, Tensor) else np.asarray(preds)
    target = target.cpu().numpy() if isinstance(target, Tensor) else np.asarray(target)
    if indexes is None:
        indexes = np.zeros_like(preds, dtype=np.int64)
    indexes = indexes.cpu().numpy() if isinstance(indexes, Tensor) else np.asarray(indexes)
    if ignore_index is not None:
        keep = target != ignore_index
        indexes, preds, target = indexes[keep], preds[keep], target[keep]
    indexes, preds, target = indexes.flatten(), preds.flatten(), target.flatten()
    results = []
    for group in get_group_indexes(indexes):
        trg, pds = target[group], preds[group]
        if not (trg == 1).any():
            if empty_target_action == "pos":
                results.append(1.0)
            elif empty_target_action == "neg":
                results.append(0.0)
        else:
            results.append(float(_reference_sndcg(trg, pds, top_k=top_k, gamma=gamma)))
    if results:
        return _retrieval_aggregate(torch.tensor(results), aggregation=aggregation).numpy()
    return np.array(0.0)


class TestSignedNDCG(RetrievalMetricTester):
    """Test class for `RetrievalSignedNormalizedDCG` metric."""

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    @pytest.mark.parametrize("empty_target_action", ["skip", "neg", "pos"])
    @pytest.mark.parametrize("k", [None, 1, 4, 10])
    @pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize("aggregation", ["mean", "median", "max", "min", _custom_aggregate_fn])
    @pytest.mark.parametrize(**_class_inputs)
    def test_class_metric(
        self,
        ddp: bool,
        indexes: Tensor,
        preds: Tensor,
        target: Tensor,
        empty_target_action: str,
        k: Optional[int],
        gamma: float,
        aggregation: Union[Literal["mean", "median", "min", "max"], Callable],
    ):
        """Test class implementation of metric."""
        metric_args = {
            "empty_target_action": empty_target_action,
            "top_k": k,
            "gamma": gamma,
            "aggregation": aggregation,
        }
        MetricTester.run_class_metric_test(
            self,
            ddp=ddp,
            preds=preds,
            target=target,
            metric_class=RetrievalSignedNormalizedDCG,
            reference_metric=partial(_reference_grouped, **metric_args),
            metric_args=metric_args,
            fragment_kwargs=True,
            indexes=indexes,
        )

    @pytest.mark.parametrize("empty_target_action", ["skip", "neg", "pos"])
    @pytest.mark.parametrize("k", [None, 4])
    def test_class_metric_ignore_index(self, empty_target_action: str, k: Optional[int]):
        """Test class implementation of metric with ignore_index argument."""
        metric_args = {"empty_target_action": empty_target_action, "top_k": k, "ignore_index": -100}
        MetricTester.run_class_metric_test(
            self,
            ddp=False,
            preds=_signed_input_ignore_index.preds,
            target=_signed_input_ignore_index.target,
            metric_class=RetrievalSignedNormalizedDCG,
            reference_metric=partial(_reference_grouped, **metric_args),
            metric_args=metric_args,
            fragment_kwargs=True,
            indexes=_signed_input_ignore_index.indexes,
        )

    @pytest.mark.parametrize(**_functional_inputs)
    @pytest.mark.parametrize("k", [None, 1, 4, 10])
    @pytest.mark.parametrize("gamma", [0.0, 1.0, 2.0])
    def test_functional_metric(self, preds: Tensor, target: Tensor, k: Optional[int], gamma: float):
        """Test functional implementation of metric."""
        MetricTester.run_functional_metric_test(
            self,
            preds=preds,
            target=target,
            metric_functional=retrieval_signed_normalized_dcg,
            reference_metric=_reference_functional,
            metric_args={},
            fragment_kwargs=True,
            top_k=k,
            gamma=gamma,
        )

    @pytest.mark.parametrize(**_class_inputs)
    def test_precision_cpu(self, indexes: Tensor, preds: Tensor, target: Tensor):
        """Test dtype support of the metric on CPU."""
        self.run_precision_test_cpu(
            indexes=indexes,
            preds=preds,
            target=target,
            metric_module=RetrievalSignedNormalizedDCG,
            metric_functional=retrieval_signed_normalized_dcg,
        )

    @pytest.mark.parametrize(**_class_inputs)
    def test_precision_gpu(self, indexes: Tensor, preds: Tensor, target: Tensor):
        """Test dtype support of the metric on GPU."""
        self.run_precision_test_gpu(
            indexes=indexes,
            preds=preds,
            target=target,
            metric_module=RetrievalSignedNormalizedDCG,
            metric_functional=retrieval_signed_normalized_dcg,
        )


@pytest.mark.parametrize(
    ("metric_args", "message"),
    [
        ({"top_k": 0}, "`top_k` has to be a positive integer or None"),
        ({"top_k": -1}, "`top_k` has to be a positive integer or None"),
        ({"top_k": 2.5}, "`top_k` has to be a positive integer or None"),
        ({"gamma": -0.5}, "`gamma` has to be a finite non-negative number"),
        ({"gamma": float("inf")}, "`gamma` has to be a finite non-negative number"),
        ({"gamma": True}, "`gamma` has to be a finite non-negative number"),
        ({"empty_target_action": "casual"}, "Argument `empty_target_action` received a wrong value `casual`."),
        ({"ignore_index": 1.5}, "Argument `ignore_index` must be an integer or None."),
    ],
)
def test_arguments_class_metric(metric_args: dict, message: str):
    """Test that wrong constructor arguments raise errors."""
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        RetrievalSignedNormalizedDCG(**metric_args)


@pytest.mark.parametrize(
    ("metric_args", "message"),
    [
        ({"top_k": 0}, "`top_k` has to be a positive integer or None"),
        ({"gamma": -1.0}, "`gamma` has to be a finite non-negative number"),
    ],
)
def test_arguments_functional_metric(metric_args: dict, message: str):
    """Test that wrong functional arguments raise errors."""
    with pytest.raises(ValueError, match=message):
        retrieval_signed_normalized_dcg(torch.rand(5), torch.tensor([1, 0, -1, 1, 0]), **metric_args)


@pytest.mark.parametrize(
    "target", [torch.tensor([2, 0, -1, 1]), torch.tensor([1, 0, -2, 1]), torch.tensor([0.5, 0.0, -1.0, 1.0])]
)
def test_rejects_labels_outside_signed_set(target: Tensor):
    """Only -1, 0 and 1 are valid labels for both interfaces."""
    preds = torch.rand(4)
    with pytest.raises(ValueError, match="`target` must only contain the values -1"):
        retrieval_signed_normalized_dcg(preds, target)
    metric = RetrievalSignedNormalizedDCG()
    with pytest.raises(ValueError, match="`target` must only contain the values -1"):
        metric.update(preds, target, indexes=torch.zeros(4, dtype=torch.long))


def test_query_with_positive_and_negative_is_not_empty():
    """A query whose labels sum to zero still has a positive and must be scored, not treated as empty."""
    metric = RetrievalSignedNormalizedDCG(empty_target_action="error")
    preds = torch.tensor([0.9, 0.1])
    target = torch.tensor([1, -1])
    expected = torch.tensor(1.0) - 1.0 / torch.log2(torch.tensor(3.0))
    assert torch.allclose(metric(preds, target, indexes=torch.zeros(2, dtype=torch.long)), expected)


def test_known_values_and_ties():
    """Hand-computed values, the negative range, and tie averaging."""
    preds = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])
    target = torch.tensor([1, -1, 0, 1, -1])
    d = 1.0 / torch.log2(torch.arange(5, dtype=torch.float32) + 2.0)
    expected = (d[0] - d[1] + d[3] - d[4]) / (d[0] + d[1])
    assert torch.allclose(retrieval_signed_normalized_dcg(preds, target), expected)
    worst = retrieval_signed_normalized_dcg(torch.tensor([0.9, 0.1]), torch.tensor([1, -1]).flip(0))
    assert torch.allclose(worst, torch.tensor(d[1] - d[0]))
    tied = retrieval_signed_normalized_dcg(torch.tensor([0.5, 0.5]), torch.tensor([1, -1]))
    assert torch.allclose(tied, torch.tensor(0.0), atol=1e-6)


@pytest.mark.parametrize("k", [None, 1, 3])
def test_without_negatives_matches_normalized_dcg(k: Optional[int]):
    """With no negative labels the signed nDCG equals the binary nDCG for any gamma."""
    for _ in range(20):
        preds = torch.rand(8)
        target = torch.randint(0, 2, (8,))
        if not target.any():
            continue
        for gamma in (0.0, 1.0, 3.0):
            assert torch.allclose(
                retrieval_signed_normalized_dcg(preds, target, top_k=k, gamma=gamma),
                retrieval_normalized_dcg(preds, target, top_k=k),
                atol=1e-6,
            )


def test_gamma_zero_matches_normalized_dcg_on_positives():
    """With ``gamma=0`` negatives act as unlabeled documents, so the metric equals nDCG on the positive labels."""
    indexes = torch.randint(0, 5, (60,))
    preds = torch.rand(60)
    target = torch.randint(-1, 2, (60,))
    signed = RetrievalSignedNormalizedDCG(gamma=0.0)(preds, target, indexes=indexes)
    binary = RetrievalNormalizedDCG()(preds, (target == 1).long(), indexes=indexes)
    assert torch.allclose(signed, binary, atol=1e-6)
