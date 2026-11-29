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
from typing import Optional

import torch
from torch import Tensor

from torchmetrics.functional.retrieval.ndcg import _dcg_sample_scores
from torchmetrics.utilities.checks import _check_retrieval_functional_inputs


def _check_signed_target(target: Tensor) -> None:
    """Check that ``target`` only contains the signed relevance labels ``-1``, ``0`` and ``1``."""
    if (
        target.numel()
        and not torch.isin(target, torch.tensor([-1, 0, 1], dtype=target.dtype, device=target.device)).all()
    ):
        raise ValueError("`target` must only contain the values -1 (negative), 0 (unlabeled) and 1 (positive)")


def _check_gamma(gamma: float) -> None:
    """Check that ``gamma`` is a finite non-negative number."""
    if not (isinstance(gamma, (int, float)) and not isinstance(gamma, bool) and gamma >= 0 and gamma != float("inf")):
        raise ValueError("`gamma` has to be a finite non-negative number")


def _signed_ndcg(preds: Tensor, target: Tensor, top_k: int, gamma: float) -> Tensor:
    """Compute the signed nDCG of a single query from already checked inputs."""
    num_positives = int((target == 1).sum())
    if num_positives == 0:
        return torch.tensor(0.0, device=preds.device)
    gains = (target == 1).float() - gamma * (target == -1).float()
    signed_dcg = _dcg_sample_scores(gains, preds, top_k, ignore_ties=False)
    ideal_ranks = torch.arange(min(num_positives, top_k), device=preds.device, dtype=torch.float32)
    ideal_dcg = (1.0 / torch.log2(ideal_ranks + 2.0)).sum()
    return signed_dcg / ideal_dcg


def retrieval_signed_normalized_dcg(
    preds: Tensor, target: Tensor, top_k: Optional[int] = None, gamma: float = 1.0
) -> Tensor:
    r"""Compute `Signed Normalized Discounted Cumulative Gain`_ (for information retrieval and recommendation).

    The signed nDCG extends nDCG to feedback with explicit negatives. Positive documents (``target == 1``) add their
    discounted gain, negative documents (``target == -1``) subtract ``gamma`` times their discounted gain, and
    unlabeled documents (``target == 0``) add nothing. The result is normalized by the ideal DCG of the positive
    documents alone:

    .. math::
        g_r = \mathbb{1}[y_{(r)} = 1] - \gamma \, \mathbb{1}[y_{(r)} = -1], \qquad
        \mathrm{sDCG@k} = \sum_{r=1}^{k} \frac{g_r}{\log_2(r + 1)}, \qquad
        \mathrm{sNDCG@k} = \frac{\mathrm{sDCG@k}}{\sum_{r=1}^{\min(P, k)} 1 / \log_2(r + 1)}

    where :math:`y_{(r)}` is the label of the document ranked :math:`r`-th by ``preds`` and :math:`P` is the number of
    positive documents. The score is at most 1 and becomes negative when negative documents are ranked high. Tied
    predictions are averaged as in :func:`~torchmetrics.functional.retrieval.retrieval_normalized_dcg`. A query without
    positive documents scores 0.

    ``preds`` and ``target`` should be of the same shape and live on the same device. ``target`` must contain only
    ``-1``, ``0`` and ``1`` and ``preds`` must be ``float``, otherwise an error is raised.

    Args:
        preds: estimated probabilities of each document to be relevant.
        target: signed relevance of each document: ``1`` positive, ``-1`` negative, ``0`` unlabeled.
        top_k: consider only the top k elements (default: ``None``, which considers them all)
        gamma: weight of a negative document relative to a positive one (default: ``1.0``)

    Return:
        A single-value tensor with the signed nDCG of the predictions ``preds`` w.r.t. the labels ``target``.

    Raises:
        ValueError:
            If ``top_k`` parameter is not `None` or an integer larger than 0.
        ValueError:
            If ``gamma`` is not a finite non-negative number.
        ValueError:
            If ``target`` contains values other than ``-1``, ``0`` and ``1``.

    References:
        *Sign-aware Recommendation Needs Sign-aware Evaluation*, NeurIPS 2026 (Evaluations & Datasets Track),
        `arXiv:2609.33346 <https://arxiv.org/abs/2609.33346>`_

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.functional.retrieval import retrieval_signed_normalized_dcg
        >>> preds = tensor([0.9, 0.8, 0.7, 0.6, 0.5])
        >>> target = tensor([1, -1, 0, 1, -1])
        >>> retrieval_signed_normalized_dcg(preds, target)
        tensor(0.2532)
        >>> retrieval_signed_normalized_dcg(preds, target, top_k=2, gamma=0.5)
        tensor(0.4197)

    """
    preds, target = _check_retrieval_functional_inputs(preds, target, allow_non_binary_target=True)
    _check_signed_target(target)
    _check_gamma(gamma)

    top_k = preds.shape[-1] if top_k is None else top_k

    if not (isinstance(top_k, int) and top_k > 0):
        raise ValueError("`top_k` has to be a positive integer or None")

    return _signed_ndcg(preds, target, top_k, float(gamma))
