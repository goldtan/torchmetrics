.. customcarditem::
   :header: Retrieval Signed Normalized Discounted Cumulative Gain (DCG)
   :image: https://pl-flash-data.s3.amazonaws.com/assets/thumbnails/text_classification.svg
   :tags: Retrieval

.. include:: ../links.rst

###############################
Retrieval Signed Normalized DCG
###############################

Module Interface
________________

.. autoclass:: torchmetrics.retrieval.RetrievalSignedNormalizedDCG
    :exclude-members: update, compute

Functional Interface
____________________

.. autofunction:: torchmetrics.functional.retrieval.retrieval_signed_normalized_dcg

References
__________

*Sign-aware Recommendation Needs Sign-aware Evaluation*, NeurIPS 2026 (Evaluations & Datasets Track).
`arXiv:2609.33346 <https://arxiv.org/abs/2609.33346>`_
